"""The Obsidian export writes one section of a daily note and keeps the rest of it."""

import os
from datetime import datetime, timedelta

import pytest

from og.base import Observation
from og.export import Exporter

DAY = '2024-03-05'
MINE = '# Tuesday\n\nCall the plumber.\n\n- [ ] water the ferns\n'


class Mall:
    """Stands for the store of observations: one list."""

    def __init__(self, *texts, event_type='terminal_command'):
        self.observations = {
            str(i): Observation(
                timestamp=datetime(2024, 3, 5, 9, i),
                observer_name='test',
                event_type=event_type,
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
    with pytest.raises(ValueError, match=note.name):
        export(note, 'ls')
    assert note.read_bytes() == b'\xff\xfe not utf-8'


def test_an_event_type_cannot_end_the_section(note):
    mall = Mall('ls', event_type='a\n%% og:end %%\nb')
    for _ in range(2):
        Exporter(mall).to_obsidian(str(note.parents[1]))
        assert note.read_text(encoding='utf-8').count('Activity Log') == 1


@pytest.mark.parametrize('data', [{'command': None}, {'command': ['ls', '-l']}, {}])
def test_an_entry_need_not_be_text(note, data):
    mall = Mall('x')
    mall.observations['0'].data = data
    assert Exporter(mall).to_obsidian(str(note.parents[1])) == 1


@pytest.mark.parametrize(
    'mine',
    [
        '> %% og:start %%\nquoted\n%% og:end %%\n',
        '  %% og:start %%\nindented\n%% og:end %%\n',
        '%% og:start %%\ntext\n%% og:end %% and more\n',
    ],
)
def test_lines_that_only_look_like_markers_are_kept(note, mine):
    note.write_text(mine, encoding='utf-8')
    export(note, 'ls')
    assert note.read_text(encoding='utf-8').startswith(mine)


def test_only_the_first_section_is_replaced(note):
    export(note, 'first')
    twice = note.read_text(encoding='utf-8') * 2
    note.write_text(twice, encoding='utf-8')
    export(note, 'second')
    text = note.read_text(encoding='utf-8')
    assert (text.count('- second'), text.count('- first')) == (1, 1)


def test_the_first_day_is_exported_whole(tmp_path):
    midnight = datetime.now().replace(hour=0, minute=0, second=0, microsecond=0)
    mall = Mall('too old', 'early')
    mall.observations['0'].timestamp = midnight - timedelta(days=2, minutes=1)
    mall.observations['1'].timestamp = midnight - timedelta(days=2)
    mall.query_by_timerange = lambda start, end, **kwargs: [
        o for o in mall.observations.values() if start <= o.timestamp <= end
    ]
    assert Exporter(mall).to_obsidian(str(tmp_path), days=2) == 1
    (only,) = (tmp_path / 'Daily Notes').iterdir()
    assert '- early' in only.read_text(encoding='utf-8')


def test_a_write_that_fails_leaves_the_note(note, monkeypatch):
    note.write_text(MINE, encoding='utf-8')

    def fail(*args):
        raise OSError('disk full')

    monkeypatch.setattr(os, 'replace', fail)
    with pytest.raises(OSError):
        export(note, 'ls')
    assert note.read_text(encoding='utf-8') == MINE
    assert list(note.parent.iterdir()) == [note]


def test_a_read_only_note_is_not_written(note):
    note.write_text(MINE, encoding='utf-8')
    note.chmod(0o444)
    if os.access(note, os.W_OK):
        pytest.skip('this user can write anything')
    with pytest.raises(PermissionError, match=note.name):
        export(note, 'ls')
    assert note.read_text(encoding='utf-8') == MINE
    note.chmod(0o644)


@pytest.mark.skipif(os.name == 'nt', reason='permissions of POSIX systems')
def test_the_permissions_of_a_note_are_kept(note):
    note.write_text(MINE, encoding='utf-8')
    note.chmod(0o640)
    export(note, 'ls')
    assert note.stat().st_mode & 0o777 == 0o640


def test_a_linked_note_stays_a_link(note, tmp_path):
    target = tmp_path / 'elsewhere.md'
    target.write_text(MINE, encoding='utf-8')
    try:
        note.symlink_to(target)
    except OSError:
        pytest.skip('no links here')
    export(note, 'ls')
    assert note.is_symlink()
    assert '- ls' in target.read_text(encoding='utf-8').replace('**terminal_command** ', '')
