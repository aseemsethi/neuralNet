import sys
import os
# make sure repository root is on import path for tests
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import json
import pytest
from backend import app, model

@pytest.fixture

def client():
    app.app.config['TESTING'] = True
    with app.app.test_client() as c:
        yield c


def test_build_and_train(client):
    # build a simple network
    resp = client.get('/')
    # root should serve HTML (HTML start string check) and not 404
    assert resp.status_code == 200
    assert resp.data.startswith(b'<!DOCTYPE html>')

    resp = client.post('/api/build_network', json={'layers': [2, 2]})
    assert resp.status_code == 200
    data = resp.get_json()
    assert data['status'] == 'ok'
    assert 'network' in data
    # perform a training step
    resp2 = client.post('/api/train_step')
    assert resp2.status_code == 200
    d2 = resp2.get_json()
    assert 'network' in d2
    assert 'error' in d2
    assert isinstance(d2['error'], float)
    assert 'previous_network' in d2
    assert d2['previous_network']['weights'] != d2['network']['weights']
    # perform full training
    resp3 = client.post('/api/train_full?steps=5')
    assert resp3.status_code == 200
    d3 = resp3.get_json()
    assert 'network' in d3
    assert 'error' in d3
    assert isinstance(d3['error'], float)
