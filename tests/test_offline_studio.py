"""Studio imports must not choose a training vocabulary for the user."""
import io
import socket

import tiktoken.registry

from vvgpt import lab, worker


def test_compact_studio_with_empty_cache(client, headers, tmp_path, monkeypatch):
    cache = tmp_path / 'tiktoken'
    cache.mkdir()
    monkeypatch.setenv('TIKTOKEN_CACHE_DIR', str(cache))
    # Other tests may already have loaded GPT-2 into the process.
    monkeypatch.setattr(tiktoken.registry, 'ENCODINGS', {})
    attempts = []

    def offline(*args, **kwargs):
        attempts.append(True)
        raise OSError('Network disabled')

    monkeypatch.setattr(socket, 'getaddrinfo', offline)
    monkeypatch.setattr(socket.socket, 'connect', offline)

    # Keep the real worker under the same network guard as the Flask client.
    def train(store, rid):
        (store.root / 'runs' / rid).mkdir()
        worker.work(store.root, rid, device='cpu')

    monkeypatch.setattr(lab, 'spawn', train)
    example = client.post('/api/datasets/example', headers=headers)
    assert example.status_code == 200, example.json
    dataset, = client.get('/api/state').json['datasets']
    assert dataset['chars'] == dataset['analysis']['prepared_chars'] > 0
    assert dataset['tokens'] is None
    config = {'dataset': example.json['id'], 'tokenizer': 'compact', 'steps': 2,
              'context': 16, 'batch': 1, 'eval_every': 1}
    run = client.post('/api/runs', headers=headers, json=config)
    assert run.status_code == 200, run.json
    rid = run.json['id']
    assert client.get(f'/api/runs/{rid}').json['run']['status'] == 'completed'
    sample = client.post('/api/sample', headers=headers, json={
        'model': f'run:{rid}', 'prompt': 'ROMEO:', 'tokens': 8})
    assert sample.status_code == 200, sample.json
    assert sample.json['enhanced']['text']
    assert not attempts and not list(cache.iterdir())

    original = client.post('/api/runs', headers=headers, json={**config, 'tokenizer': 'gpt2'})
    assert original.status_code == 400 and attempts
    assert 'GPT-2' in original.json['error'] and 'Compact' in original.json['error']
    assert len(client.get('/api/state').json['runs']) == 1


def test_prepared_character_limit_and_legacy_counts(app, client, headers):
    store = app.extensions['store']
    store.execute('INSERT INTO datasets VALUES(?,?,?,?,?,?)',
                  ('old', 'legacy.txt', 250, 900, 'legacy', 0))

    def upload(count):
        text = ('e\u0301' * count).encode()
        return client.post('/api/datasets', headers=headers,
                           data={'file': (io.BytesIO(text), 'sample.txt')})

    short = upload(199)
    assert short.status_code == 400 and 'prepared characters' in short.json['error']
    assert upload(200).status_code == 200
    new, old = client.get('/api/state').json['datasets']
    assert new['chars'] == 200 and new['tokens'] is None
    assert old['chars'] == 900 and old['tokens'] == 250
