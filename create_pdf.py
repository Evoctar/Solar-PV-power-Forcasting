"""
Enhanced Premium PDF Generator
Converts markdown to a high-end professional PDF report.
"""

import os
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle, PageBreak
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_JUSTIFY
import re

def parse_markdown_to_platypus_tags(text):
    """Simple converter for markdown inline tags to ReportLab paragraph tags"""
    # Handle bold **text**
    text = re.sub(r'\*\*(.*?)\*\*', r'<b>\1</b>', text)
    # Handle italics _text_
    text = re.sub(r'_(.*?)_', r'<i>\1</i>', text)
    # Handle escaping HTML-like characters
    # Note: We should be careful about & since we are adding tags, 
    # but basic paragraph content might have them.
    return text

def create_pdf_from_markdown(md_file, pdf_file):
    """Convert markdown to a premium PDF report"""
    
    # Read markdown file
    with open(md_file, 'r', encoding='utf-8') as f:
        content = f.read()
    
    doc = SimpleDocTemplate(pdf_file, pagesize=A4,
                          topMargin=0.75*inch, bottomMargin=0.75*inch,
                          leftMargin=0.85*inch, rightMargin=0.85*inch)
    
    # Color Palette
    PRIMARY = colors.HexColor('#2C3E50')   # Navy
    SECONDARY = colors.HexColor('#3498DB') # Blue
    TEXT = colors.HexColor('#333333')      
    LIGHT_BG = colors.HexColor('#F8FAFC')
    
    styles = getSampleStyleSheet()
    
    title_style = ParagraphStyle('Title', parent=styles['Heading1'], fontSize=28, textColor=colors.black, fontName='Times-Bold', alignment=TA_CENTER)
    h1_style = ParagraphStyle('H1', parent=styles['Heading1'], fontSize=18, textColor=colors.black, fontName='Times-Bold', spaceBefore=24, spaceAfter=12, keepWithNext=True)
    h2_style = ParagraphStyle('H2', parent=styles['Heading2'], fontSize=15, textColor=colors.black, fontName='Times-Bold', spaceBefore=18, spaceAfter=10, keepWithNext=True)
    h3_style = ParagraphStyle('H3', parent=styles['Heading3'], fontSize=13, textColor=colors.black, fontName='Times-Bold', spaceBefore=14, spaceAfter=8, keepWithNext=True)
    body_style = ParagraphStyle('Body', parent=styles['Normal'], fontSize=11, leading=16, textColor=TEXT, fontName='Times-Roman', spaceAfter=12, alignment=TA_JUSTIFY)
    
    story = []
    lines = content.split('\n')
    i = 0
    
    while i < len(lines):
        line = lines[i].strip()
        if not line:
            i += 1
            continue
            
        # Headers
        if line.startswith('# '):
            story.append(Spacer(1, 1.5*inch))
            story.append(Paragraph(line[2:], title_style))
            story.append(PageBreak())
        elif line.startswith('## '):
            story.append(Paragraph(line[3:], h1_style))
        elif line.startswith('### '):
            story.append(Paragraph(line[4:], h2_style))
        elif line.startswith('---'):
            story.append(Spacer(1, 0.1*inch))
            
        # Images
        elif line.startswith('!['):
            match = re.search(r'!\[.*?\]\((.*?)\)', line)
            if match:
                img_path = match.group(1).split('?')[0]
                if not os.path.isabs(img_path):
                    img_path = os.path.join(os.path.dirname(md_file), img_path)
                if os.path.exists(img_path):
                    try:
                        img = Image(img_path, width=5.5*inch, height=3.2*inch)
                        img.hAlign = 'CENTER'
                        story.append(img)
                        story.append(Spacer(1, 0.15*inch))
                    except: pass
        
        # Tables
        elif '|' in line and i + 1 < len(lines) and '|' in lines[i+1]:
            table_lines = []
            while i < len(lines) and '|' in lines[i]:
                table_lines.append(lines[i])
                i += 1
            
            table_data = []
            for tline in table_lines:
                if '---' not in tline:
                    cells = [cell.strip() for cell in tline.split('|')]
                    if cells[0] == '': cells = cells[1:]
                    if cells[-1] == '': cells = cells[:-1]
                    processed_cells = [Paragraph(parse_markdown_to_platypus_tags(c), ParagraphStyle('TC', fontName='Helvetica', fontSize=9)) for c in cells]
                    table_data.append(processed_cells)
            
            if table_data:
                col_w = [doc.width/len(table_data[0])] * len(table_data[0])
                if len(col_w) > 0: col_w[0] = col_w[0] * 1.5 # First col wider
                t = Table(table_data, colWidths=col_w)
                t.setStyle(TableStyle([
                    ('BACKGROUND', (0, 0), (-1, 0), PRIMARY),
                    ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
                    ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
                    ('BACKGROUND', (0, 1), (-1, -1), colors.white),
                    ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, LIGHT_BG]),
                    ('GRID', (0, 0), (-1, -1), 0.5, colors.grey),
                    ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
                    ('TOPPADDING', (0, 0), (-1, -1), 6),
                    ('BOTTOMPADDING', (0, 0), (-1, -1), 6),
                ]))
                story.append(t)
                story.append(Spacer(1, 0.2*inch))
            i -= 1 # adjust back as we incremented correctly in while
            
        # Lists
        elif line.startswith('* ') or line.startswith('- '):
            text = parse_markdown_to_platypus_tags(line[2:])
            story.append(Paragraph(f"&bull; {text}", body_style))
            
        # Code
        elif line.startswith('```'):
            i += 1
            code_lines = []
            while i < len(lines) and not lines[i].strip().startswith('```'):
                code_lines.append(lines[i])
                i += 1
            inner_code = '\n'.join(code_lines).replace('<', '&lt;').replace('>', '&gt;')
            cp = Paragraph(f"<font name='Courier' size='8'>{inner_code.replace('\n', '<br/>')}</font>", 
                          ParagraphStyle('CP', leading=10, leftIndent=10))
            t = Table([[cp]], colWidths=[doc.width])
            t.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, -1), colors.HexColor('#F1F5F9')),
                ('BOX', (0, 0), (-1, -1), 0.5, colors.grey),
            ]))
            story.append(t)
            story.append(Spacer(1, 0.15*inch))
            
        # Para
        else:
            story.append(Paragraph(parse_markdown_to_platypus_tags(line), body_style))
            
        i += 1
    
    doc.build(story)

if __name__ == "__main__":
    create_pdf_from_markdown(r"j:\Code\Python\DATASCINCE\comprehensive_documentation.md", 
                             r"j:\Code\Python\DATASCINCE\comprehensive_report.pdf")
    print("Done.")
