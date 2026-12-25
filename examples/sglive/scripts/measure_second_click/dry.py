"""Stands in for macos.DesktopPage on a browser without a window. It checks the program, not macOS."""

import asyncio

from gateway.desktop import macos

LIST = """() => [...document.querySelectorAll('button,a[href],input,select,textarea,[role=button],[role=link],[role=checkbox],[role=radio],[role=menuitem],[role=tab],[role=slider]')]
 .map(e => [e, e.getBoundingClientRect()]).filter(([e, r]) => r.width && r.bottom > 0 && r.top < innerHeight && !e.disabled && e.checkVisibility())
 .map(([e, r]) => ({role: e.matches('a,[role=link]') ? 'link' : e.matches('[type=checkbox],[role=checkbox]') ? 'checkbox' : e.matches('[type=radio],[role=radio]') ? 'radio' : e.matches('input,textarea') ? 'field' : e.matches('select') ? 'dropdown' : 'button',
  name: (e.ariaLabel || e.innerText || e.labels?.[0]?.innerText || e.placeholder || e.value || '').trim(), rect: [r.left, r.top, r.right, r.bottom]})).filter(c => c.name).slice(0, 60)"""
HIT = """([x, y]) => { const e = document.elementFromPoint(x, y), b = e?.closest('button,a,[role=button]') ?? e;
 return e && [b.tagName + b.id, b.matches('button,a,[role=button]') ? (b.ariaLabel || b.innerText).trim() : '']; }"""


class Desk:
    url = "desktop://macos"
    pointer_bar = None

    def __init__(self, page) -> None:
        self.page = page
        self.target = macos.Target(1, 1, (0, 0, 1280, 800), 1, (0, 0, 1280, 800), 0)
        self.now = []
        self.acts = []

    def foreground(self):
        return self.target

    def apps_on_other_screens(self):
        return []

    async def title(self):
        return await self.page.title()

    async def page_ready(self, target):
        return False

    async def elements(self, target):
        self.now = await self.page.evaluate(LIST)
        return [
            {**control, "element": None, "state": "", "in_page": True}
            for control in self.now
        ]

    def in_place(self, target, control, action):
        x, y = target.point(action["x"], action["y"])
        return any(
            c["name"] == control["name"]
            and c["rect"][0] <= x < c["rect"][2]
            and c["rect"][1] <= y < c["rect"][3]
            for c in self.now
        )

    def focus(self, target):
        return None

    def is_text_field(self, element):
        return False

    async def screenshot(self, type="jpeg", quality=70, timeout=0, *, target=None):
        shot = await self.page.screenshot(type="jpeg", quality=quality)
        self.now = await self.page.evaluate(LIST)
        return shot

    async def action_hits(self, target, action):
        if "x" not in action:
            return (None,)
        self.now = await self.page.evaluate(LIST)
        hit = await self.page.evaluate(HIT, [*target.point(action["x"], action["y"])])
        return (tuple(hit) if hit else None,)

    def same_hits(self, target, before, after):
        return before == after

    def security_switch(self, *args):
        return None

    def buttons_within(self, *args):
        return []

    def presses_checkout(self, *args):
        return False

    def leave_system_prompts(self):
        pass

    async def act(self, target, action, control=None, **kw):
        self.acts.append(action)
        x, y = target.point(action["x"], action["y"])
        await self.page.mouse.move(x, y)
        await asyncio.sleep(0.15)
        if action["action"] == "drag":
            await self.page.mouse.down()
            await self.page.mouse.move(
                *target.point(action["to_x"], action["to_y"]), steps=8
            )
            await self.page.mouse.up()
        else:
            click = self.page.mouse.click(
                x,
                y,
                delay=80,
                click_count=2 if action["action"] == "double_click" else 1,
            )
            # macOS does not wait for the page to take the click, so neither does this.
            self.click = asyncio.create_task(click)
            await asyncio.sleep(0.1)
