package sglive

import (
	"context"
	"encoding/json"
	"os"
	"slices"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
)

// TestSettingsRisk: the gateway's test_client_risk.py reads the same table.
func TestSettingsRisk(t *testing.T) {
	data, err := os.ReadFile("testdata/risk_settings.json")
	if err != nil {
		t.Fatal(err)
	}
	var table struct {
		Asks       [][4]string `json:"asks"` // app, title, role, name
		DoesNotAsk [][4]string `json:"does_not_ask"`
	}
	if err := json.Unmarshal(data, &table); err != nil {
		t.Fatal(err)
	}
	if len(table.Asks) == 0 || len(table.DoesNotAsk) == 0 {
		t.Fatal("the table is empty")
	}
	for want, rows := range map[bool][][4]string{true: table.Asks, false: table.DoesNotAsk} {
		for _, r := range rows {
			if changesSecurity(r[0], r[1], r[2], r[3:], "") != want {
				t.Errorf("%q asks: %v, want %v", r, !want, want)
			}
		}
	}
}

// settingsScreen shows one control of System Settings as number 3.
type settingsScreen struct {
	clickScreen
	title, role string
}

func (s *settingsScreen) Look(context.Context) (Look, error) {
	name := ""
	if len(s.labels) > 0 {
		name = s.labels[0]
	}
	return Look{View: "v1", App: "System Settings", Title: s.title, Controls: []proto.ScreenControl{{}, {}, {Role: s.role, Name: name}}}, nil
}

// The page and the kind of a control are from the look that the click was planned on.
func TestHandAsksBeforeASecuritySwitch(t *testing.T) {
	for name, tc := range map[string]struct{ title, role, label, element, ask string }{
		"a switch":                          {"Network", "checkbox", "Firewall", "", "Firewall"},
		"a switch named by its page":        {"Full Disk Access", "checkbox", "Terminal", "", "Terminal (Full Disk Access)"},
		"a button in place of one":          {"Privacy & Security", "button", "Turn Off…", "", "Turn Off… (Privacy & Security)"},
		"only the model names it":           {"Network", "checkbox", "Active", "the Firewall switch", "Active (Network)"},
		"a row that opens the page":         {"Network", "row", "Firewall", "Firewall", ""},
		"a switch of a new page":            {"Device Control and Data Access", "checkbox", "Terminal", "", "Terminal (Device Control and Data Access)"},
		"a switch of something else":        {"Displays", "checkbox", "True Tone", "", ""},
		"a row that the model misses":       {"Network", "row", "Wi-Fi", "the Firewall switch", ""},
		"a button that the model describes": {"Displays", "button", "Night Shift", "Turn On…", ""},
	} {
		t.Run(name, func(t *testing.T) {
			var h Hand
			screen := &settingsScreen{clickScreen{labels: []string{tc.label}, press: Result{Result: Done}}, tc.title, tc.role}
			h.Begin("a", screen)
			outcome(&h, Event{Request: "a", Name: "look"})
			got := outcome(&h, clicking("v1", tc.element))
			// Confirmed tells the gateway that the act cannot be undone, and a switch can.
			if want := (Result{Result: Done}); got != want {
				t.Errorf("%+v, want %+v", got, want)
			}
			steps := []string{"watch", "front", "target", "press t1"}
			if tc.ask != "" {
				steps = []string{"watch", "front", "target", "confirm click " + tc.ask, "front", "press t1"}
			}
			if !slices.Equal(screen.steps[2:], steps) { // after the look
				t.Errorf("steps %q, want %q", screen.steps, steps)
			}
		})
	}
}

// Nobody says what kind of control a key presses, so it asks unless the page or the name is harmless.
func TestHandAsksBeforeAKeyOnASwitch(t *testing.T) {
	for name, tc := range map[string]struct {
		title, key string
		labels     []string
		field      bool
		view       string
		after      bool // another act since the look
		ask        string
	}{
		"Space on a switch":           {"Full Disk Access", "Space", []string{"Terminal"}, false, "v1", false, "Space (Terminal (Full Disk Access))"},
		"Return on a switch":          {"Network", "Enter", []string{"Firewall"}, false, "v1", false, "Enter (Firewall)"},
		"without a name":              {"Sharing", "Space", nil, false, "v1", false, "Space (Sharing)"},
		"without a name or a page":    {"", "Space", nil, false, "v1", false, "Space"},
		"a harmless page":             {"Displays", "Space", []string{"True Tone"}, false, "v1", false, ""},
		"a harmless page, now behind": {"Displays", "Space", []string{"Terminal"}, false, "v1", true, "Space (Terminal)"},
		"a harmless switch":           {"Network", "Space", []string{"Wi-Fi"}, false, "v1", false, ""},
		"Return in the search field":  {"Privacy & Security", "Enter", []string{"Search"}, true, "v1", false, ""},
		"Return with a default":       {"Privacy & Security", "Enter", []string{"Password", "Turn Off…"}, true, "v1", false, "Enter (Turn Off… (Privacy & Security))"},
		"a key that presses nothing":  {"Privacy & Security", "ArrowDown", nil, false, "v1", false, ""},
		"a spoken key":                {"Privacy & Security", "Space", []string{"FileVault"}, false, "", false, ""}, // a known gap
	} {
		t.Run(name, func(t *testing.T) {
			var h Hand
			screen := &settingsScreen{clickScreen{labels: tc.labels, field: tc.field, press: Result{Result: Done}}, tc.title, "checkbox"}
			h.Begin("a", screen)
			outcome(&h, Event{Request: "a", Name: "look"})
			if tc.after {
				outcome(&h, Event{Request: "a", Name: "act", Arguments: Act{Action: proto.ScreenKey, View: "v1", Key: "Tab"}})
			}
			screen.steps, screen.asked = nil, ""
			got := outcome(&h, Event{Request: "a", Name: "act", Arguments: Act{Action: proto.ScreenKey, View: tc.view, Key: tc.key}})
			if want := (Result{Result: Done}); got != want {
				t.Errorf("%+v, want %+v", got, want)
			}
			want := tc.ask
			if want != "" {
				want = "key " + want
			}
			if screen.asked != want {
				t.Errorf("asked %q, want %q", screen.asked, want)
			}
		})
	}
}

// The look says what kind of control is at a place, if the name there is still the same.
func TestHandAsksBeforePointingAtASwitch(t *testing.T) {
	look := func(title, role string) Look {
		return Look{View: "v1", App: "System Settings", Title: title, Size: [2]float64{2000, 1000}, Controls: []proto.ScreenControl{
			{Role: "row", Name: "Terminal", Rect: [4]float64{0, 0, 1000, 100}},
			{Role: role, Name: "Terminal", Rect: [4]float64{900, 40, 940, 60}},
		}}
	}
	at := func(x, y float64) Act { return Act{Action: proto.ScreenClick, View: "v1", X: &x, Y: &y} }
	twice := at(460, 50)
	twice.Action = proto.ScreenDoubleClick
	drag := Act{Action: proto.ScreenDrag, View: "v1", Strokes: [][][2]float64{{{1, 1}, {460, 50}}}}
	old := at(460, 50)
	old.View = "v0"
	for name, tc := range map[string]struct {
		title, role  string
		act          Act
		labels, ends []string
		ask          string
	}{
		"a switch":               {"Full Disk Access", "checkbox", at(460, 50), []string{"Terminal"}, nil, "Terminal (Full Disk Access)"},
		"twice":                  {"Full Disk Access", "checkbox", twice, []string{"Terminal"}, nil, "Terminal (Full Disk Access)"},
		"a switch of a new page": {"Brand New", "checkbox", at(460, 50), []string{"Terminal"}, nil, "Terminal (Brand New)"},
		"a link":                 {"Full Disk Access", "link", at(460, 50), []string{"Terminal"}, nil, ""},
		"another name by now":    {"Full Disk Access", "link", at(460, 50), []string{"Zoom"}, nil, "Zoom (Full Disk Access)"},
		"the row around it":      {"Full Disk Access", "checkbox", at(10, 50), []string{"Terminal"}, nil, "Terminal (Full Disk Access)"},
		"nothing listed":         {"Full Disk Access", "checkbox", at(900, 900), nil, nil, " called the switch"},
		"a harmless page":        {"Displays", "checkbox", at(460, 50), []string{"Terminal"}, nil, ""},
		"an app into the list":   {"Full Disk Access", "row", drag, []string{"Zoom"}, []string{"Terminal"}, "Zoom to Terminal"},
		"a slider":               {"Displays", "slider", drag, []string{"Brightness"}, nil, ""},
	} {
		t.Run(name, func(t *testing.T) {
			tc.act.Element = map[bool]string{true: "the switch"}[tc.labels == nil]
			j := tc.act.judge(proto.ScreenTargetResult{Target: "t1", Labels: tc.labels, Ends: tc.ends}, look(tc.title, tc.role))
			got := j.What
			if j.To != "" {
				got += " to " + j.To
			}
			if j.Said != "" {
				got += " called " + j.Said
			}
			if got != tc.ask || (j.Action != "") != (tc.ask != "") || j.final {
				t.Errorf("asks %q (%+v), want %q", got, j, tc.ask)
			}
		})
	}
	if j := old.judge(proto.ScreenTargetResult{Labels: []string{"Terminal"}}, look("Full Disk Access", "checkbox")); j.Action != "" {
		t.Errorf("an old look: %+v", j) // the helper has no target for it either
	}
}
