"""The Obsidian export writes one section of a daily note and keeps the rest of it."""

from datetime import datetime

import pytest

from og.base import Observation
from og.export import Exporter

DAY = '2024-03-05'
MINE = '# Tuesday\n\nCall the plumber.\n\n- [ ] water the ferns\n'


class Mall:
    """Stands for the store of observations: one list."""

    def __init__(self, *texts):
        self.observations = {
            str(i): Observation(
                timestamp=datetime(2024, 3, 5, 9, i),
                observer_name='test',
                event_type='terminal_command',
                data={'command': text},
            )
            for i, text in enumerate(texts)
        }

    def list_stores(self):
        return ['test']

    def get_store(self, name):
        return self.observations


@pytest.fixture
def note(tmp_path):
    path = tmp_path / 'Daily Notes' / f'{DAY}.md'
    path.parent.mkdir()
    return path


def export(note, *texts):
    return Exporter(Mall(*texts)).to_obsidian(str(note.parents[1]))


def test_a_new_note_has_the_day_and_the_log(note):
    assert export(note, 'ls', 'pwd') == 1
    text = note.read_text(encoding='utf-8')
    assert text.startswith(f'# {DAY}\n')
    assert '- 09:00 **terminal_command** - ls\n- 09:01 **terminal_command** - pwd\n' in text
    assert 'Total observations: 2' in text


@pytest.mark.parametrize('mine', [MINE, MINE.rstrip('\n'), '', 'é ✓\n', '\ufeff# BOM\n'])
def test_a_note_that_exists_is_kept(note, mine):
    note.write_text(mine, encoding='utf-8')
    export(note, 'ls')
    text = note.read_text(encoding='utf-8')
    assert text.startswith(mine)
    assert text.count('**terminal_command** - ls') == 1


def test_a_second_export_replaces_its_own_section_only(note):
    note.write_text(MINE, encoding='utf-8')
    export(note, 'first')
    with note.open('a', encoding='utf-8') as f:
        f.write('\nWritten after the log.\n')
    before = note.read_text(encoding='utf-8')
    export(note, r'second \1 \g<0>')
    text = note.read_text(encoding='utf-8')
    assert text == before.replace('- first', r'- second \1 \g<0>')
    export(note, r'second \1 \g<0>')
    assert note.read_text(encoding='utf-8') == text


def test_line_endings_are_kept(note):
    mine = MINE.replace('\n', '\r\n').encode()
    note.write_bytes(mine)
    export(note, 'one')
    export(note, 'two')
    data = note.read_bytes()
    assert data.startswith(mine) and b'- two\r\n' in data and b'- one' not in data
    assert data.count(b'\n') == data.count(b'\r\n')


def test_an_entry_cannot_end_the_section(note):
    note.write_text(MINE, encoding='utf-8')
    text = 'x\n%% og:end %%\n%% og:start %%\ny'
    export(note, text)
    once = note.read_text(encoding='utf-8')
    export(note, text)
    assert note.read_text(encoding='utf-8') == once
    assert once.count('- 09:00') == 1


@pytest.mark.parametrize('lost', ['%% og:end %%', '%% og:start %%'])
def test_a_section_with_a_lost_marker_is_left_alone(note, lost):
    note.write_text(MINE, encoding='utf-8')
    export(note, 'first')
    kept = note.read_text(encoding='utf-8').replace(lost + '\n', '') + 'Below the log.\n'
    note.write_text(kept, encoding='utf-8')
    export(note, 'second')
    export(note, 'third')
    text = note.read_text(encoding='utf-8')
    assert text.startswith(kept)
    assert '- third' in text and '- second' not in text


def test_a_note_that_cannot_be_read_is_not_written(note):
    note.write_bytes(b'\xff\xfe not utf-8')
    with pytest.raises(UnicodeDecodeError):
        export(note, 'ls')
    assert note.read_bytes() == b'\xff\xfe not utf-8'
