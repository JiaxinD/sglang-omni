package main

// What the settings and the rest of the app know of the SGLive in this app
// (docs/sglive.md): sgliveNow, openSGLive, closeSGLive, sgliveChanged and
// sgliveRecognizer in sglive_run*.go. All of it runs on the main thread.

type sglivePhase int

const (
	sgliveClosed sglivePhase = iota
	sgliveStarting
	sgliveOpen
	sgliveFailed
)

// sgliveView is the state of the bar.
type sgliveView struct {
	Phase sglivePhase
	Mic   bool
	// Problem is what the user can do about a failure, or about what is
	// missing before a start; empty: nothing is wrong.
	Problem string
}
