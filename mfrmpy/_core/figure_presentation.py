"""Separate manuscript titles/notes from graphics without changing plotted data.

APA figure components: https://apastyle.apa.org/style-grammar-guidelines/tables-figures/figures
Panel labels, legends, data labels and unavailable-result messages stay in the image.
"""
import html
import textwrap

MODES = ('explained', 'manuscript')
DEFAULT_PRESENTATION = 'manuscript'

# APA-style components for the offline report. Keep tables scrollable on
# narrow screens and leave the scientific SVG coordinates untouched.
REPORT_STYLE = """
body { margin: 2.5rem auto; padding: 0 1.5rem; max-width: 68rem;
       color: #171717; background: white; font: 1rem/1.5 Georgia, "Times New Roman", serif; }
h1 { font-size: 1.5rem; line-height: 1.25; margin: 0 0 1rem; }
h2 { font-size: 1rem; margin: .4rem 0 1rem; }
p { max-width: 82ch; margin: .6rem 0; overflow-wrap: anywhere; }
pre { font: .875rem/1.45 monospace; white-space: pre-wrap; overflow-wrap: anywhere; }
details { margin: 1rem 0; }
summary { cursor: pointer; font-weight: bold; }
.result, figure { margin: 2.5rem 0; }
.result h2, figure h2 { font-style: italic; font-weight: normal; }
strong, h2 { break-after: avoid; }
section { overflow-x: auto; }
table { border-collapse: collapse; border-block: 1.25pt solid; font-variant-numeric: tabular-nums; }
th, td { padding: .35rem .75rem; vertical-align: top; }
thead { border-bottom: 1px solid; }
th { text-align: center; font-weight: normal; }
td { text-align: right; }
th:first-child, td:first-child { text-align: left; }
tr { break-inside: avoid; }
svg { display: block; max-width: 100%; height: auto; }
@media print {
  body { margin: 0; padding: 0; font-size: 11pt; }
  figure { break-inside: avoid; }
  section { overflow: visible; }
  table { width: 100%; font-size: 9pt; }
  td, th { padding: .2em; overflow-wrap: anywhere; }
}
"""


def mode(value):
    if value not in MODES:
        raise ValueError('Unknown figure presentation mode')
    return value


def figure_note(fig, detail, brief="", *, width=100, **style):
    """Keep the full explanation for exports. Draw only information needed to read the plot."""
    fig._mfrm_full_note = detail
    if brief:
        fig.supxlabel(textwrap.fill(brief, width), fontsize=8, **style)


def matplotlib_figure(fig, presentation=DEFAULT_PRESENTATION):
    """Apply to a newly constructed figure; retain a separate caption in both modes."""
    mode(presentation)
    title = getattr(fig, '_suptitle', None)
    note = getattr(fig, '_supxlabel', None)
    titles = [title.get_text()] if title and title.get_text() else []
    fig._mfrm_display_note = note.get_text() if note else ""
    full = getattr(fig, "_mfrm_full_note", fig._mfrm_display_note)
    notes = [full] if full else []
    axes = [ax for ax in fig.axes if ax.get_label() != '<colorbar>']
    # Titles identifying panels of a multi-panel map remain essential labels.
    if len(axes) == 1 and axes[0].get_title():
        titles.append(axes[0].get_title())
        if presentation == 'manuscript':
            axes[0].set_title('')
    fig._mfrm_caption = dict(title='; '.join(titles), notes=notes)
    if presentation == 'manuscript':
        # Detach the artists so layout and any later user-supplied title work normally.
        if title is not None:
            title.remove()
            fig._suptitle = None
        if note is not None and getattr(fig, "_mfrm_scale_warning", ""):
            note.set_text(fig._mfrm_scale_warning)
        elif note is not None:
            note.remove()
            fig._supxlabel = None
    return fig


def plotly_figure(fig, presentation='explained'):
    """Copy before removing only overall titles and outside-plot explanatory notes."""
    import plotly.graph_objects as go
    mode(presentation)
    out = go.Figure(fig)
    meta = dict(out.layout.meta) if isinstance(out.layout.meta, dict) else {}
    prior = meta.get('mfrm_presentation', {})
    title = out.layout.title.text or prior.get('title', '')
    notes, keep = list(prior.get('notes', [])), []
    for annotation in out.layout.annotations or ():
        outside = (annotation.xref == 'paper' and annotation.yref == 'paper' and isinstance(annotation.y, (int, float))
                   and (annotation.y < 0 or annotation.y > 1 or (annotation.yshift or 0) < -30))
        explanatory = annotation.name == 'mfrm_note' or (outside and not annotation.showarrow)
        if explanatory:
            if annotation.text not in notes: notes.append(annotation.text)
        if presentation != 'manuscript' or not explanatory: keep.append(annotation)
    meta['mfrm_presentation'] = dict(mode=presentation, title=title, notes=notes)
    out.update_layout(meta=meta)
    if presentation == 'manuscript':
        out.layout.title = None
        out.layout.annotations = tuple(keep)
        out.update_layout(margin_t=40, margin_b=65)
    return out


def caption_text(caption, analysis_id=''):
    parts = [caption.get('title', '')]
    parts.extend('Note. ' + note for note in caption.get('notes', []) if note)
    if analysis_id: parts.append('Analysis ID: ' + analysis_id)
    return '\n\n'.join(part for part in parts if part)


def caption_html(caption, *, heading="", brief="", guide="", explained=False):
    """Show a reading cue once. Keep extended notes accessible without scripts."""
    parts = []
    if brief and not explained:
        parts.append("<p><em>Note.</em> " + html.escape(brief) + "</p>")
    title = caption.get("title", "")
    details = []
    if title and title != heading and not explained:
        details.append("<p><em>" + html.escape(title) + "</em></p>")
    seen = {" ".join(brief.split())}
    for value in [*caption.get("notes", []), guide]:
        clean = " ".join(value.split())
        if clean and clean not in seen:
            details.append("<p>" + html.escape(value) + "</p>")
            seen.add(clean)
    if details:
        parts.append("<details><summary>Figure notes</summary>" + "".join(details) + "</details>")
    return "\n".join(parts)
