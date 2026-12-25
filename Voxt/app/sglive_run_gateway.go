package main

// The process of the SGLive in this app: its permissions, its start, the keys
// that it holds, and the pauses while Voxt records for itself (docs/sglive.md).

import (
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"sync"
	"time"

	"github.com/egoist/mygo"
	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/local"
	"github.com/sgl-project/sglang-omni/Voxt/internal/providers"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/sglive"
)

// micAskWait is how long macOS's question for the microphone may stay open.
const micAskWait = 5 * time.Minute

var (
	errSGLiveUpdated = errors.New("another version of Voxt is on the disk")
	errSGLiveUnread  = errors.New("the permissions of SGLive are not known")
	errSGLiveKey     = errors.New("the key of SGLive's model could not be read")
	errSGLiveWasOpen = errors.New("the bar was open")
)

// gatewayInApp looks for SGLive once: views ask at each build. Tests replace it.
var gatewayInApp = sync.OnceValues(func() (sglive.Gateway, bool) {
	resources, err := mygo.App.Path(mygo.PathResources)
	if err != nil || runtime.GOOS != "darwin" || runtime.GOARCH != "arm64" {
		return sglive.Gateway{}, false
	}
	return sglive.FindGateway(resources)
})

// sgliveShipped reports whether this Voxt contains SGLive. VOXTNEW_SGLIVE names
// another one, and then Voxt starts none. Tests replace it.
var sgliveShipped = func() bool {
	_, ok := gatewayInApp()
	return ok && os.Getenv(sgliveEnv) == ""
}

// runSGLive opens the bar and returns when it is gone, with the reason. ctx ends it.
func (a *app) runSGLive(ctx context.Context, start int, model settings.TaskModel) error {
	gateway, _ := gatewayInApp()
	gateway.Log = a.logSGLive
	if a.logDir != "" {
		gateway.LogDir = filepath.Join(a.logDir, "sglive")
	}
	gateway.Started = func(pid int) { a.followSGLive(pid, true) }
	gateway.Ended = func(pid int) { a.followSGLive(pid, false) }
	gateway.Mic = func(on bool) { a.post(func() { a.sgliveMicIs(start, on) }) }
	err := a.runGateway(ctx, start, gateway, model)
	if err != nil && ctx.Err() == nil && !errors.Is(err, sglive.ErrClosed) {
		a.logSGLive("warning", err.Error())
	}
	return err
}

func (a *app) runGateway(ctx context.Context, start int, gateway sglive.Gateway, m settings.TaskModel) error {
	if a.host.stale != nil && a.host.stale() {
		return errSGLiveUpdated
	}
	if err := a.askForSGLive(ctx, gateway); err != nil {
		return err
	}
	model, err := a.sgliveModel(m)
	if err != nil {
		return err
	}
	ears, err := sglive.Listen(a.hearForSGLive, a.logSGLive)
	if err != nil {
		return err
	}
	defer ears.Close()
	process, err := gateway.Start(ctx, model, ears.Address)
	if err != nil {
		return err
	}
	a.sgliveHolds.follow(process)
	defer a.sgliveHolds.follow(nil)
	defer context.AfterFunc(ctx, process.Stop)()
	a.post(func() { a.sgliveOpened(start, process) })
	if err := process.Wait(); err != nil && !errors.Is(err, sglive.ErrClosed) {
		return errors.Join(errSGLiveWasOpen, err)
	} else {
		return err
	}
}

// sgliveModel reads the key of m, whose address was checked before.
func (a *app) sgliveModel(m settings.TaskModel) (sglive.Model, error) {
	model := sglive.Model{BaseURL: m.BaseURL, Name: m.Model}
	if a.keys != nil {
		key, err := a.keys.Get(providers.Account(local.LLM, m.Provider))
		if err != nil {
			return model, fmt.Errorf("%w: %w", errSGLiveKey, err)
		}
		model.Key = key
	}
	p, _ := providers.Setup(a.settings.Get(), m.Provider)
	preset, err := providers.Config(p).Resolve()
	if err != nil {
		return model, err
	}
	if field, patch, ok := preset.Shape(m.Model); ok {
		model.Request = &sglive.RequestShape{MaxTokensField: field, ExtraBody: patch}
	}
	return model, nil
}

// sgliveMissing are the permissions that Voxt does not have, as the helper calls them.
type sgliveMissing []string

func (m sgliveMissing) Error() string { return "Voxt does not have: " + strings.Join(m, ", ") }

func (m sgliveMissing) text() string {
	var labels []string
	for _, name := range m {
		switch name {
		case proto.PermissionMicrophone:
			labels = append(labels, i18n.T("Microphone"))
		case proto.PermissionAccessibility:
			labels = append(labels, i18n.T("Accessibility"))
		case proto.PermissionScreenRecording:
			labels = append(labels, i18n.T("Screen Recording"))
		case proto.PermissionInputMonitoring:
			labels = append(labels, i18n.T("Input Monitoring"))
		}
	}
	return i18n.T("SGLive did not start, because Voxt does not have these permissions: %s. Allow Voxt for each in System Settings → Privacy & Security, then try again. If that does not help, quit and reopen Voxt.",
		strings.Join(labels, i18n.X("list", ", ")))
}

// askForSGLive has macOS ask the user for each permission that is missing. The
// gateway reads its own: macOS can judge it apart from Voxt.
func (a *app) askForSGLive(ctx context.Context, gateway sglive.Gateway) error {
	var got proto.PermissionsResult
	ask := func(name string, wait time.Duration) error {
		call, done := context.WithTimeout(ctx, wait)
		defer done()
		return a.askHelper(call, proto.MethodPermissionsRequest, proto.PermissionsRequestParams{Permission: name}, &got)
	}
	if err := ask(proto.PermissionMicrophone, micAskWait); err != nil {
		return fmt.Errorf("%w: %w", errSGLiveUnread, err)
	}
	var missing sgliveMissing
	for _, asked := range []bool{false, true} {
		has, err := gateway.Permissions(ctx)
		if err != nil {
			return fmt.Errorf("%w: %w", errSGLiveUnread, err)
		}
		missing = nil
		if got.Microphone != proto.PermGranted {
			missing = append(missing, proto.PermissionMicrophone)
		}
		for _, permission := range []struct {
			name string
			has  bool
		}{
			{proto.PermissionAccessibility, has.Accessibility},
			{proto.PermissionScreenRecording, has.ScreenRecording},
			{proto.PermissionInputMonitoring, has.InputMonitoring},
		} {
			if !permission.has {
				missing = append(missing, permission.name)
				if !asked {
					_ = ask(permission.name, sgliveAskWait) // without the question, the text still names it
				}
			}
		}
		if len(missing) == 0 {
			return nil
		}
	}
	return missing
}

// sgliveFollow has the helper follow what the running gateway holds down.
type sgliveFollow struct {
	mu  sync.Mutex // held during the calls, so that they arrive in order
	pid int        // 0 without a gateway
}

func (a *app) screenFollow(pid int, on bool) (released int, err error) {
	ctx, done := context.WithTimeout(context.Background(), sgliveAskWait)
	defer done()
	var got proto.ScreenFollowResult
	err = a.askHelper(ctx, proto.MethodScreenFollow, proto.ScreenFollowParams{PID: pid, On: on}, &got)
	return got.Released, err
}

// followSGLive has the helper follow process pid until on is false, and then
// release what the process left down.
func (a *app) followSGLive(pid int, on bool) {
	f := &a.sgliveFollow
	f.mu.Lock()
	defer f.mu.Unlock()
	f.pid = 0
	if on {
		f.pid = pid
	}
	if released, err := a.screenFollow(pid, on); err != nil {
		a.logSGLive("warning", "keys that SGLive holds stay down if it crashes: "+err.Error())
	} else if released > 0 {
		a.logSGLive("warning", fmt.Sprintf("SGLive left %d keys or mouse buttons down, which are released now", released))
	}
}

// followSGLiveAgain tells a new helper of the gateway that runs.
func (a *app) followSGLiveAgain() {
	a.async(func() {
		f := &a.sgliveFollow
		f.mu.Lock()
		defer f.mu.Unlock()
		if f.pid != 0 {
			_, _ = a.screenFollow(f.pid, true) // the end of the gateway logs what is wrong
		}
	})
}

// sgliveHolds keeps all sound from SGLive while Voxt records the microphone.
type sgliveHolds struct {
	mu         sync.Mutex // held during the write, so that the lines are in order
	recordings int
	process    *sglive.Run
}

func (h *sgliveHolds) held() bool {
	h.mu.Lock()
	defer h.mu.Unlock()
	return h.recordings > 0
}

// follow tells process, if there is one, of the recordings from now on.
func (h *sgliveHolds) follow(process *sglive.Run) {
	h.mu.Lock()
	defer h.mu.Unlock()
	h.process = process
	if process != nil && h.recordings > 0 {
		process.SetHold(true)
	}
}

func (h *sgliveHolds) count(change int) {
	h.mu.Lock()
	defer h.mu.Unlock()
	before := h.recordings > 0
	h.recordings += change
	if now := h.recordings > 0; now != before && h.process != nil {
		h.process.SetHold(now)
	}
}

// heldAudio is the microphone of Voxt's own recordings. A hold lasts as long as
// Record, so also a failure or a new helper ends it.
type heldAudio struct {
	session.Audio
	holds *sgliveHolds
}

func (h heldAudio) Record(ctx context.Context, id string, p proto.CaptureParams, fn func(session.AudioEvent)) (proto.CaptureResult, error) {
	h.holds.count(1)
	defer h.holds.count(-1)
	return h.Audio.Record(ctx, id, p, fn)
}
