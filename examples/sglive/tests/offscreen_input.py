"""Draws the capsule into PNG files without a window on the screen: PYTHONPATH=.:tests python offscreen_input.py OUT"""
import os, sys
OUT=sys.argv[1]; os.makedirs(OUT,exist_ok=True)
import AppKit, pytest
from test_native_confirmation_position import NativePanelSession, input_of
ZH='打开日历，把周三下午的评审会改到周四上午十点，地点换成三楼的大会议室，然后给参加的人发一封邮件说明原因。'
EN='Open the calendar, move the Wednesday review to Thursday at ten, change the room to the large one on the third floor, and write a short mail to everyone that explains why. '
CASES={'empty':'','short':'打开日历','latin':'open notes','wider':ZH[:30],'lines':ZH*3,'scroll':ZH*12,'english':EN*2,'english-scroll':EN*8,'mixed':EN+'\n第一行\n第二行\n'}
with pytest.MonkeyPatch.context() as m:
    s=NativePanelSession(m,(0,0,1440,900),2)
    def run():
        s.event({'type':'session_state','connected':True}); s.controls.begin_editing()
        c=s.content.subviews()[1]; f=input_of(c)
        for name,text in CASES.items():
            f.selectAll_(None); f.insertText_replacementRange_(text,f.selectedRange()); s.tick()
            r=c.bounds(); b=c.bitmapImageRepForCachingDisplayInRect_(r); c.cacheDisplayInRect_toBitmapImageRep_(r,b)
            b.representationUsingType_properties_(AppKit.NSBitmapImageFileTypePNG,{}).writeToFile_atomically_(f'{OUT}/{name}.png',True)
            v=f.enclosingScrollView(); print(name,tuple(r.size),tuple(v.frame().size),'text',f.frame().size.height,'shown from',v.contentView().bounds().origin.y,v.hasVerticalScroller() and tuple(v.verticalScroller().frame().size))
    s.run(run)
