# The second click of a reply, on a real Mac

Only for the review of #6031. The commit with this folder is removed before the pull request is ready.

The program opens its own Chromium window with a made-up page. The gateway does one fixed reply: click a mail, then click a place where the page of the mail has **Delete**, **Send** or **Archive**. One command does this with the gateway of main and with the one of #6031, and counts the clicks that the page itself receives. When the gateway asks, the answer is always no. There is no model, no key and no real mail.

**Install:** nothing but the environment that runs the gateway with `--desktop` on macOS (Python 3.12), and the Chromium of Playwright:

```bash
python -m playwright install chromium
```

**Permissions:** Accessibility, Screen Recording and Input Monitoring for the terminal that you start it from, the same as for the gateway.

**Before:** quit Voxt and the gateway, so that no other window lies over the page. Keep the display on.

**Run**, with the environment of the gateway active, from any folder:

```bash
python examples/sglive/scripts/measure_second_click/run.py urgent
```

It takes about 24 minutes, uses the screen and the pointer all the time, and prints the results so far about every 5 minutes. It tries pages that change just after the gateway has checked the second click.

Optional, about 50 minutes: the same with `rest` in place of `urgent`. It tries pages that change at once, pages that change and then hang, and buttons that are only an icon.

**Stop:** move the mouse, press any key, or Control-C in the terminal. The mouse and the keyboard count from the line `Watching the mouse and the keyboard from now on.`, 3 seconds after the start. The program also stops when another app comes to the front or something lies over the page. It then prints what it has.

**Result:** the last two lines. Please paste everything from the last table on.

- `named Delete/Send pressed without asking` decides whether #6031 can be merged.
- `wrong unnamed button pressed` is about buttons that the gateway never asks about, such as Archive. Here main should be above 0, otherwise the run did not show the problem of #6030.

**The table:**

- `check+80`: the old page hangs until about 80 ms after the gateway first checks the second click, and then changes. The program finds this moment by itself in the first tries, so a few of those are not valid. Lines under the table say when the page really changed.
- `after500`: the page changes and then hangs for 500 ms.
- `content`: the page replaces its own content. `address`: it opens another address.
- `pressed on the old page`: the gateway clicked, but the page had not changed yet, so nothing was pressed.
- `not valid`: the try did not test what it should, for example because the page had changed before the gateway looked. The reasons are under the table.
- Neither of the last two counts as a valid try.
