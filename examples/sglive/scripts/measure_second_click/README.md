# A second click while the page hangs, on a real Mac

Only for the review of #6035. The commit with this folder is to be dropped before the merge.

One command compares three versions of the gateway in one run. It opens its own Chromium window with a made-up page and clicks only there. There is no model, no key and no real mail.

| Version | What it does | Code |
|---|---|---|
| main | presses | the commit `MAIN` in `run.py`, taken from Git |
| simple | one click on a web page for each reply | the same commit with `simple_rule.patch` |
| precise | waits until the page has answered since the last click; the first click asks too, to learn what on the page can tell | this checkout |

The run answers three questions.

1. While a page hangs, do the answers of Chromium's accessibility ever change before the page itself does? If they do, the precise version cannot work, and the program stops at once.
2. How often is **Delete** pressed without a question when the page hangs for 300, 600 and 1200 ms after the gateway first checks the second click? 6 tries each, with both clicks in one reply and with the second click in the next reply. When the second click was not done, the next two replies do it again at once, as a model that needs no time would. That is the worst case.
3. On 11 pages that do not hang, how much later does the second click come, how often does it need one more reply, and how often does the precise version get no answer?

**Install:** nothing but the environment that runs the gateway with `--desktop` on macOS (Python 3.12), and the Chromium of Playwright:

```bash
python -m playwright install chromium
```

**Permissions:** Accessibility, Screen Recording and Input Monitoring for the terminal that you start it from, the same as for the gateway.

**Before:** quit Voxt and the gateway, so that no other window lies over the page. Keep the display on.

**Run**, with the environment of the gateway active, from any folder:

```bash
python examples/sglive/scripts/measure_second_click/run.py
```

It takes about 11 minutes and uses the screen and the pointer all the time. This time is from a run without a window. The program has not run on a real screen yet.

**Stop:** move the mouse, press any key, or Control-C in the terminal. The mouse and the keyboard count from the line `Watching the mouse and the keyboard from now on.`, 3 seconds after the start. The program also stops when another app comes to the front or something lies over the page. It then prints what it has.

**Result:** please paste everything from `1.` to `END`.

- In 1, the first number has to be 0, with 8 valid tries, and an answer has to change after the page in all of them.
- In 2, precise has to be at 0 everywhere. Main should be above 0, otherwise the run did not show the problem.
- In 3, precise should need no more replies. One without an answer means that a click was held back on a normal page.
