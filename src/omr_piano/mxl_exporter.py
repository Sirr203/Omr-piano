"""MusicXML 3.1 builder and strictly compliant compressed .mxl packager."""

import zipfile
from xml.sax.saxutils import escape

import numpy as np


TYPES = {
    4.0: 'whole', 2.0: 'half', 1.0: 'quarter',
    0.5: 'eighth', 0.25: '16th', 0.125: '32nd', 0.0625: '64th',
}

DIV = 8

_SHARP_SET_BY_FIFTHS = {
    0: set(), 1: {'F'}, 2: {'F', 'C'}, 3: {'F', 'C', 'G'},
    4: {'F', 'C', 'G', 'D'}, 5: {'F', 'C', 'G', 'D', 'A'},
    6: {'F', 'C', 'G', 'D', 'A', 'E'}, 7: {'F', 'C', 'G', 'D', 'A', 'E', 'B'},
}
_FLAT_SET_BY_FIFTHS = {
    -1: {'B'}, -2: {'B', 'E'}, -3: {'B', 'E', 'A'}, -4: {'B', 'E', 'A', 'D'},
    -5: {'B', 'E', 'A', 'D', 'G'}, -6: {'B', 'E', 'A', 'D', 'G', 'C'},
    -7: {'B', 'E', 'A', 'D', 'G', 'C', 'F'},
}

_ACC_TO_ALTER = {
    'sharp': 1, 'flat': -1, 'natural': 0,
    'double-sharp': 2, 'doublesharp': 2,
    'flat-flat': -2, 'doubleflat': -2,
}
_ACC_XML_NAME = {
    'sharp': 'sharp', 'flat': 'flat', 'natural': 'natural',
    'double-sharp': 'double-sharp', 'doublesharp': 'double-sharp',
    'flat-flat': 'flat-flat', 'doubleflat': 'flat-flat',
}


def _type_dots(d):
    if d in TYPES:
        return TYPES[d], 0
    base = d / 1.5
    if base in TYPES:
        return TYPES[base], 1
    closest = min(TYPES.keys(), key=lambda v: abs(v - d))
    return TYPES[closest], 0


def _rest_pieces(beats):
    out = []
    rem = float(beats)
    for v in (4.0, 2.0, 1.0, 0.5, 0.25, 0.125):
        while rem >= v - 1e-6:
            out.append(v)
            rem -= v
    return out


def _pitch_of(n, carry, key_fifths):
    letter = n['note'][0]
    octave = int(n['note'][1:])
    if key_fifths >= 0:
        key_alter = 1 if letter in _SHARP_SET_BY_FIFTHS.get(key_fifths, set()) else 0
    else:
        key_alter = -1 if letter in _FLAT_SET_BY_FIFTHS.get(key_fifths, set()) else 0
    acc = n.get('acc')
    if acc in _ACC_TO_ALTER:
        alter = _ACC_TO_ALTER[acc]
        carry[(letter, octave)] = alter
    elif (letter, octave) in carry:
        alter = carry[(letter, octave)]
    else:
        alter = key_alter
    return letter, alter, octave, acc


def _note_xml(n, dur, staff_no, voice, carry, chord, stem, key_fifths):
    L, al, oc, acc = _pitch_of(n, carry, key_fifths)
    t, dots = _type_dots(dur)
    s = '<note>' + ('<chord/>' if chord else '')
    s += f'<pitch><step>{L}</step>'
    if al:
        s += f'<alter>{al}</alter>'
    s += f'<octave>{oc}</octave></pitch>'
    s += f'<duration>{max(1, int(round(dur * DIV)))}</duration>'
    s += f'<voice>{voice}</voice><type>{t}</type>'
    s += '<dot/>' * dots
    if acc and acc in _ACC_XML_NAME:
        s += f'<accidental>{_ACC_XML_NAME[acc]}</accidental>'
    if stem:
        s += f'<stem>{stem}</stem>'
    s += f'<staff>{staff_no}</staff></note>'
    return s


def _rest_xml(beats, staff_no, voice):
    o = ''
    for v in _rest_pieces(beats):
        t, dots = _type_dots(v)
        o += (f'<note><rest/><duration>{max(1, int(round(v * DIV)))}</duration>'
              f'<voice>{voice}</voice><type>{t}</type>'
              + '<dot/>' * dots +
              f'<staff>{staff_no}</staff></note>')
    return o


def _backup(beats):
    dur = int(round(beats * DIV))
    return f'<backup><duration>{dur}</duration></backup>' if dur > 0 else ''


def _voice_xml(units_at, staff_no, voice, carry, key_fifths):
    x = ''
    cur = 0.0
    for t0, u in sorted(units_at, key=lambda p: p[0]):
        if t0 - cur > 1e-6:
            x += _rest_xml(t0 - cur, staff_no, voice)
            cur = t0
        if u.get('is_rest'):
            x += _rest_xml(u['dur'], staff_no, voice)
        else:
            stem = 'up' if u['sdir'] < 0 else 'down'
            for k, n in enumerate(sorted(u['notes'], key=lambda n: -n['cy'])):
                x += _note_xml(n, u['dur'], staff_no, voice, carry, k > 0, stem, key_fifths)
        cur += u['dur']
    return x, cur


def build_musicxml(notes, STRUCT, staves, beats_per_measure=4,
                   key_fifths=0, tempo=80, title='Piano',
                   time_beats=None, time_type=4,
                   barlines_by_sys=None, clefs_by_staff=None):
    """Build a MusicXML 3.1 score-partwise string for a 2-staff piano part."""
    if not notes and not STRUCT:
        return ''

    if time_beats is None:
        if beats_per_measure == int(beats_per_measure):
            time_beats = int(beats_per_measure)
        else:
            time_beats = int(round(beats_per_measure * 2))
            time_type = 8
    beat_total = float(time_beats) * (4.0 / float(time_type))

    if staves:
        n_systems = max(s.get('system', i // 2) for i, s in enumerate(staves)) + 1
    else:
        n_systems = max((n.get('system', 0) for n in notes), default=0) + 1

    sys_measures = []
    for si in range(n_systems):
        m_from_notes = max(
            [n.get('measure_in_system', 0) for n in notes if n.get('system', 0) == si],
            default=-1,
        ) + 1
        m_from_bars = (len(barlines_by_sys[si]) + 1) if (barlines_by_sys and si in barlines_by_sys) else 0
        sys_measures.append(max(1, m_from_notes, m_from_bars))

    offs = np.cumsum([0] + sys_measures).tolist()
    n_meas = int(offs[-1])

    clef1 = clefs_by_staff.get(0, 'G') if clefs_by_staff else 'G'
    clef2 = clefs_by_staff.get(1, 'F') if clefs_by_staff else 'F'
    c1_line = 2 if clef1 == 'G' else 4
    c2_line = 2 if clef2 == 'G' else 4

    parts = []
    for M in range(n_meas):
        si = 0
        for i, o in enumerate(offs[1:]):
            if M < o:
                si = i
                break
        mi = M - int(offs[si])

        x = f'<measure number="{M + 1}">'
        if M == 0:
            x += (f'<attributes>'
                  f'<divisions>{DIV}</divisions>'
                  f'<key><fifths>{int(key_fifths)}</fifths></key>'
                  f'<time><beats>{int(time_beats)}</beats><beat-type>{int(time_type)}</beat-type></time>'
                  f'<staves>2</staves>'
                  f'<clef number="1"><sign>{clef1}</sign><line>{c1_line}</line></clef>'
                  f'<clef number="2"><sign>{clef2}</sign><line>{c2_line}</line></clef>'
                  f'</attributes>'
                  f'<direction placement="above">'
                  f'<direction-type><metronome>'
                  f'<beat-unit>quarter</beat-unit><per-minute>{int(tempo)}</per-minute>'
                  f'</metronome></direction-type>'
                  f'<sound tempo="{int(tempo)}"/></direction>')

        for staff_no in (1, 2):
            st_idx = si * 2 + (staff_no - 1)
            cls_ = STRUCT.get((st_idx, mi))
            vb = 1 if staff_no == 1 else 5
            if not cls_:
                x += _rest_xml(beat_total, staff_no, vb)
                x += _backup(beat_total)
                continue
            carry = {}
            v1, v2 = [], []
            t = 0.0
            maj_count = {}
            for cl in cls_:
                if len(cl) == 1 and not cl[0].get('is_rest'):
                    d = cl[0]['sdir']
                    maj_count[d] = maj_count.get(d, 0) + 1
            maj = max(maj_count, key=maj_count.get) if maj_count else 1
            for cl in cls_:
                cl.sort(key=lambda u: (u.get('is_rest', False), u['sdir'] != maj))
                v1.append((t, cl[0]))
                v2 += [(t, u) for u in cl[1:]]
                t += cl[0]['dur']
            xv, tot = _voice_xml(v1, staff_no, vb, carry, key_fifths)
            if beat_total - tot > 1e-6:
                xv += _rest_xml(beat_total - tot, staff_no, vb)
                tot = beat_total
            x += xv + _backup(tot)
            if v2:
                xv2, tot2 = _voice_xml(v2, staff_no, vb + 1, carry, key_fifths)
                if beat_total - tot2 > 1e-6:
                    xv2 += _rest_xml(beat_total - tot2, staff_no, vb + 1)
                    tot2 = beat_total
                x += xv2 + _backup(tot2)

        if M == n_meas - 1:
            x += '<barline location="right"><bar-style>light-heavy</bar-style></barline>'
        parts.append(x + '</measure>')

    safe_title = escape(str(title))
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<!DOCTYPE score-partwise PUBLIC "-//Recordare//DTD MusicXML 3.1 Partwise//EN" '
        '"http://www.musicxml.org/dtds/partwise.dtd">\n'
        f'<score-partwise version="3.1">'
        f'<work><work-title>{safe_title}</work-title></work>'
        f'<part-list><score-part id="P1"><part-name>Piano</part-name></score-part></part-list>'
        f'<part id="P1">' + ''.join(parts) + '</part></score-partwise>'
    )


def write_mxl(xml_str, mxl_path, xml_name='score.xml'):
    """Package MusicXML string into an uncompressed-mimetype .mxl ZIP archive."""
    container = (
        f'<?xml version="1.0" encoding="UTF-8"?>\n'
        f'<container><rootfiles>'
        f'<rootfile full-path="{xml_name}" '
        f'media-type="application/vnd.recordare.musicxml+xml"/>'
        f'</rootfiles></container>'
    )
    with zipfile.ZipFile(mxl_path, 'w') as z:
        zi = zipfile.ZipInfo('mimetype')
        zi.compress_type = zipfile.ZIP_STORED
        z.writestr(zi, 'application/vnd.recordare.musicxml')
        z.writestr('META-INF/container.xml', container, zipfile.ZIP_DEFLATED)
        z.writestr(xml_name, xml_str.encode('utf-8'), zipfile.ZIP_DEFLATED)

    with zipfile.ZipFile(mxl_path) as z:
        info = z.infolist()
        assert info[0].filename == 'mimetype', 'mimetype must be the first ZIP entry'
        assert info[0].compress_type == zipfile.ZIP_STORED, 'mimetype must use ZIP_STORED'
        assert z.read('mimetype') == b'application/vnd.recordare.musicxml'
    return mxl_path


def export_mxl(notes, STRUCT, staves, out_mxl,
               beats_per_measure=4, key_fifths=0, tempo=80, title='Piano',
               time_beats=None, time_type=4,
               barlines_by_sys=None, clefs_by_staff=None):
    """Build MusicXML and write compressed .mxl output."""
    xml = build_musicxml(
        notes, STRUCT, staves,
        beats_per_measure=beats_per_measure,
        key_fifths=key_fifths, tempo=tempo, title=title,
        time_beats=time_beats, time_type=time_type,
        barlines_by_sys=barlines_by_sys, clefs_by_staff=clefs_by_staff,
    )
    write_mxl(xml, out_mxl)
    return out_mxl
