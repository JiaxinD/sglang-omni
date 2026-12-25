package session

import (
	"context"
	"errors"
	"slices"
	"strings"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

// TestUtterance: audio of SGLive's microphone becomes text as a dictation does,
// with the dictionary, beside a session, and nobody else sees it.
func TestUtterance(t *testing.T) {
	heard := &fakeFile{text: " open aura link, stop "}
	h := newHarness(t, heard, nil, func(cfg *Config, s *settings.Settings) {
		s.Dictionary.ASRHints, s.Privacy.LogText, s.Features.EndWord = true, true, "stop"
		cfg.ResolveASR = func(context.Context, Kind, settings.Settings) ASRReadiness {
			return ASRReadiness{ASR: heard, ASRInfo: Model{ID: "doubao"}}
		}
	})
	voice := slices.Concat(quietFrame, quietFrame, frame, frame, frame, quietFrame, quietFrame)
	text, err := h.m.Utterance(t.Context(), voice, "doubao", []string{"SGLive"})
	if err != nil || text != "open VoxtNew, stop" {
		t.Fatalf("got %q, %v", text, err)
	}
	if !slices.Equal(heard.hints, []string{"SGLive", "VoxtNew"}) {
		t.Errorf("hints %q", heard.hints)
	}
	if h.hist.all() != nil || len(h.rec.all()) > 0 || h.m.Current().State != Idle {
		t.Errorf("history %+v, snapshots %+v", h.hist.all(), h.rec.all())
	}
	if logs := strings.Join(h.logs, "\n"); strings.Contains(logs, "open") {
		t.Errorf("the log has the words: %s", logs)
	}

	if text, err := h.m.Utterance(t.Context(), slices.Repeat(quietFrame, 10), "doubao", nil); err != nil || text != "" || heard.calls != 1 {
		t.Errorf("a quiet room: %q, %v, %d requests", text, err, heard.calls)
	}
	if _, err := h.m.Utterance(t.Context(), voice, "whisper", nil); !errors.Is(err, ErrOtherModel) || heard.calls != 1 {
		t.Errorf("another model: %v, %d requests", err, heard.calls)
	}
}

// TestUtteranceIsCancelled: SGLive drops a request when the user goes on talking.
func TestUtteranceIsCancelled(t *testing.T) {
	started := make(chan struct{}, 1)
	heard := &fakeFile{transcribeStarted: started, transcribeGate: make(chan struct{})}
	h := newHarness(t, heard, nil, func(cfg *Config, _ *settings.Settings) {
		cfg.ResolveASR = func(context.Context, Kind, settings.Settings) ASRReadiness {
			return ASRReadiness{ASR: heard, ASRInfo: Model{ID: "doubao"}}
		}
	})
	ctx, cancel := context.WithCancel(t.Context())
	go func() { <-started; cancel() }()
	if _, err := h.m.Utterance(ctx, slices.Repeat(frame, 5), "doubao", nil); err == nil {
		t.Error("a cancelled request has a text")
	}
}
