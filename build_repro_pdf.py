"""Render REPRO.md as REPRO_RL_lchen743.pdf using ReportLab."""
from pathlib import Path
from xml.sax.saxutils import escape
from matplotlib.font_manager import FontProperties, findfont
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle

font_path = findfont(FontProperties(family='DejaVu Sans', weight='normal'))
font_bold = findfont(FontProperties(family='DejaVu Sans', weight='bold'))
pdfmetrics.registerFont(TTFont('DejaVu', font_path))
pdfmetrics.registerFont(TTFont('DejaVuBold', font_bold))
styles = getSampleStyleSheet()
body = ParagraphStyle('body2', fontName='DejaVu', fontSize=8.0, leading=11.7, spaceAfter=6, alignment=TA_LEFT)
heading = ParagraphStyle('heading2', fontName='DejaVuBold', fontSize=11, leading=14, spaceBefore=10, spaceAfter=5, keepWithNext=True)
title = ParagraphStyle('title2', fontName='DejaVuBold', fontSize=15, leading=19, spaceAfter=10, keepWithNext=True)
cell = ParagraphStyle('cell2', fontName='DejaVu', fontSize=6.7, leading=9)

doc = SimpleDocTemplate('REPRO_RL_lchen743.pdf', pagesize=(612,792), rightMargin=43,leftMargin=43, topMargin=42,bottomMargin=43, title='REPRO - Reinforcement Learning')
lines = Path('REPRO.md').read_text(encoding='utf-8').splitlines()
story = []
i = 0
while i < len(lines):
    line = lines[i]
    if line.startswith('|'):
        entries = []
        while i < len(lines) and lines[i].startswith('|'):
            parts = [x.strip().replace('`','') for x in lines[i].strip('|').split('|')]
            if not all(set(x) <= set(' -:') for x in parts):
                entries.append([Paragraph(escape(x),cell) for x in parts])
            i += 1
        table = Table(entries, colWidths=[120,135,271], repeatRows=1, hAlign='LEFT')
        table.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#e7edf3')),('GRID',(0,0),(-1,-1),0.25,colors.HexColor('#aeb8c1')),('VALIGN',(0,0),(-1,-1),'TOP'),('TOPPADDING',(0,0),(-1,-1),4),('BOTTOMPADDING',(0,0),(-1,-1),4)]))
        story.append(table)
        story.append(Spacer(1,6))
        continue
    if line.strip():
        if line.startswith('# '):
            story.append(Paragraph(escape(line[2:]),title))
        elif line.startswith('## '):
            story.append(Paragraph(escape(line[3:]),heading))
        else:
            text = line.replace('`','').replace('**','')
            story.append(Paragraph(escape(text),body))
    i += 1

def page(canvas, doc):
    canvas.setFont('DejaVu', 7)
    canvas.setFillColor(colors.grey)
    canvas.drawRightString(569, 25, f'REPRO | {doc.page}')

doc.build(story, onFirstPage=page, onLaterPages=page)
print('Saved REPRO_RL_lchen743.pdf')
