"""The clickable slot map: a small Streamlit component that draws one tile per parking slot."""
import streamlit as st

# First slot number of each row. Slots are numbered along the rows in the PKLot camera images.
ROW_STARTS = {"PUCPR": [1, 23, 45, 67, 89], "UFPR04": [1, 10, 16, 22], "UFPR05": [1, 11, 21, 30, 38]}
WIDEST = 12                                # longer rows are split over several lines

CSS = """
.lot { display: flex; flex-direction: column; gap: 14px; padding: 16px; border-radius: 8px; background: #212320;
       border: 1px solid #383B35; font-family: 'Source Code Pro', monospace; }
.row { display: flex; flex-direction: column; gap: 8px; }
.row + .row { border-top: 1px dashed #4A4E45; padding-top: 12px; }
.name { font-size: 12px; line-height: 16px; font-weight: 500; color: #B8BCA4; }
.line { display: grid; gap: 8px; }
button { all: unset; box-sizing: border-box; position: relative; min-width: 0; height: 48px; border-radius: 8px; cursor: pointer;
         display: flex; flex-direction: column; align-items: center; justify-content: center; text-align: center;
         background: #292B27; border: 1px solid #383B35; color: #E3E3DD; transition: background-color 120ms ease-out; }
button:hover { background: #333532; }
button b { font-size: 12px; line-height: 17px; font-weight: 500; font-variant-numeric: tabular-nums; }
button small { font: 700 11px/15px 'Lato', sans-serif; color: #B8BCA4; }
button.free { background: #0F3822; border-color: #4DE082; }
button.free:hover { background: #14492C; }
button.free b, button.free small { color: #86EFAC; }
button.none { background: transparent; border-style: dashed; }
button.none b { color: #8F9379; }
button.rec { box-shadow: 0 0 0 2px #EEC200; }
button.sel { outline: 2px solid #C8F000; outline-offset: 3px; }
button:focus-visible { outline: 2px solid #E3E3DD; outline-offset: 3px; }
button i { position: absolute; top: -8px; right: -6px; width: 17px; height: 17px; border-radius: 50%; background: #EEC200;
           color: #231B00; font: 700 11px/17px 'Lato', sans-serif; }
@container (max-width: 520px) {
  .line { grid-template-columns: repeat(6, minmax(0, 1fr)) !important; }
}
:host, .wrap { container-type: inline-size; display: block; }
@media (prefers-reduced-motion: reduce) { button { transition: none; } }
"""

JS = """
export default function ({ data, parentElement, setTriggerValue }) {
  const lot = parentElement.querySelector('.lot');
  const active = parentElement.activeElement || document.activeElement;
  const focused = active && lot.contains(active) ? active.dataset.id : null;
  const add = (parent, tag, cls, text) => {
    const el = document.createElement(tag);
    if (cls) el.className = cls;
    if (text !== undefined) el.textContent = text;
    parent.appendChild(el);
    return el;
  };
  lot.replaceChildren();
  for (const row of data.rows) {
    const box = add(lot, 'div', 'row');
    add(box, 'div', 'name', row.name);
    for (const slots of row.lines) {
      const line = add(box, 'div', 'line');
      line.style.gridTemplateColumns = `repeat(${data.columns}, minmax(0, 1fr))`;
      for (const s of slots) {
        const tile = add(line, 'button', [s.status, s.rank ? 'rec' : '', s.id === data.selected ? 'sel' : ''].join(' '));
        tile.type = 'button';
        tile.dataset.id = s.id;
        tile.title = s.tip;
        tile.setAttribute('aria-label', s.tip);
        tile.setAttribute('aria-pressed', String(s.id === data.selected));
        add(tile, 'b', '', s.id);
        add(tile, 'small', '', { free: 'Free', occ: 'Occ', none: 'No data' }[s.status]);
        if (s.rank) add(tile, 'i', '', s.rank);
        tile.onclick = () => setTriggerValue('clicked', s.id);
      }
    }
  }
  if (focused) lot.querySelector(`[data-id="${focused}"]`)?.focus();
}
"""

_component = st.components.v2.component("slot_map", html='<div class="wrap"><div class="lot"></div></div>', css=CSS, js=JS)


def rows_of(lot, slot_ids):
    "The lot's rows, each split into lines of at most WIDEST slots."
    ids = sorted(slot_ids)
    starts = ROW_STARTS.get(lot, [ids[0]])
    rows = []
    for start, stop in zip(starts, starts[1:] + [ids[-1] + 1]):
        row = [i for i in ids if start <= i < stop]
        n_lines = -(-len(row) // WIDEST)
        size = -(-len(row) // n_lines)
        rows.append([row[i:i + size] for i in range(0, len(row), size)])
    return rows


def slot_map(lot, slots, selected, on_click, key="slot_map"):
    """Draw the map. `slots` maps each slot number to its status ("free", "occ" or "none"), rank (1-3 or None) and tip.
    After a click, the slot number is in st.session_state[key].clicked when on_click runs."""
    rows = rows_of(lot, slots)
    data = {"selected": selected, "columns": max(len(line) for row in rows for line in row),
            "rows": [{"name": f"Row {n} · slots {row[0][0]}–{row[-1][-1]}",
                      "lines": [[{"id": i, **slots[i]} for i in line] for line in row]} for n, row in enumerate(rows, 1)]}
    _component(data=data, key=key, on_clicked_change=on_click)
