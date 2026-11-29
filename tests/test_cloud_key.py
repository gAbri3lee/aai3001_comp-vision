"""A rejected cloud API key is reported as such, and the cloud reference is four-class."""
import json
import os
from unittest.mock import Mock, patch

import numpy as np
import pytest
import requests

from cloud_service import create_app as create_service
from config import CLASS_NAMES, PROJECT_ROOT, detector_settings, load_config
from detectors import CloudDetector, CloudKeyError, DetectorError
from helpers import ENDPOINT, FakeDetector, make_args, running, wait_for


def test_health_is_open_and_says_whether_the_key_is_accepted():
    client = create_service(Mock(), load_config()).test_client()
    with patch.dict(os.environ, {'VISIONAID_API_KEY': 'right'}):
        for headers, accepted in (({}, False), ({'X-API-Key': 'wrong'}, False), ({'X-API-Key': 'right'}, True)):
            response = client.get('/health', headers=headers)
            assert response.status_code == 200 and response.json['key_accepted'] is accepted
    with patch.dict(os.environ, {'VISIONAID_API_KEY': ''}):
        assert client.get('/health').json['key_accepted'] is True


def cloud_detector():
    args = make_args('--backend', 'cloud', '--endpoint', ENDPOINT, '--api-key', 'secret')
    return CloudDetector(detector_settings(args))


def health_reply(**extra):
    reply = Mock()
    reply.json.return_value = {'status': 'ready', 'model': 'rfdetr-nano', 'classes': list(CLASS_NAMES), **extra}
    return reply


def test_client_sends_the_key_to_health_and_raises_when_it_is_refused():
    detector = cloud_detector()
    with patch('requests.get', return_value=health_reply(key_accepted=False)) as get:
        with pytest.raises(CloudKeyError, match='API key rejected'):
            detector.health()
    assert get.call_args.kwargs['headers'] == {'X-API-Key': 'secret'}
    for extra in ({'key_accepted': True}, {}):  # accepted, or a service without the field
        with patch('requests.get', return_value=health_reply(**extra)):
            assert detector.health()['status'] == 'ready'


def test_a_401_from_detect_is_a_key_error_and_other_failures_are_not():
    detector = cloud_detector()
    frame = np.zeros((40, 80, 3), dtype=np.uint8)
    with patch.object(detector.session, 'post', return_value=Mock(status_code=401)):
        with pytest.raises(CloudKeyError):
            detector.predict(frame)
    with patch.object(detector.session, 'post', side_effect=requests.ConnectionError('down')):
        with pytest.raises(DetectorError) as caught:
            detector.predict(frame)
    assert not isinstance(caught.value, CloudKeyError)


class RefusingCloud(FakeDetector):
    error = CloudKeyError('Cloud API key rejected. Check --api-key or VISIONAID_API_KEY.')
    refuse_health = True

    def health(self):
        if self.refuse_health:
            raise self.error
        return {'status': 'ready'}

    def predict(self, frame):
        raise self.error


def codes(client):
    return [h['code'] for h in client.get('/status').json['health']]


def test_switching_with_a_bad_key_is_refused_with_a_key_message():
    cloud = RefusingCloud('rfdetr-nano')
    with running({'local': FakeDetector('yolov8n'), 'cloud': cloud}, '--endpoint', ENDPOINT) as (state, client):
        response = client.post('/mode', json={'backend': 'cloud'})
        assert response.status_code == 503 and response.json['mode'] == 'local'
        assert response.json['error'].startswith('Cloud API key rejected')


def test_fallback_names_the_key_and_a_later_outage_is_reported_as_an_outage():
    cloud = RefusingCloud('rfdetr-nano')
    cloud.refuse_health = False  # an older service: only /detect refuses the key
    with running({'local': FakeDetector('yolov8n'), 'cloud': cloud}, '--endpoint', ENDPOINT) as (state, client):
        assert client.post('/mode', json={'backend': 'cloud'}).status_code == 200
        assert wait_for(lambda: 'cloud_key_rejected' in codes(client))
        status = client.get('/status').json
        assert status['mode'] == 'local' and 'cloud_unreachable' not in codes(client)
        assert 'Cloud API key rejected, using local.' in [h['message'] for h in status['health']]
        cloud.refuse_health, cloud.error = True, DetectorError('connection refused')
        response = client.post('/mode', json={'backend': 'cloud'})
        assert response.json['error'].startswith('Cloud unreachable')
        assert 'cloud_unreachable' in codes(client) and 'cloud_key_rejected' not in codes(client)


def test_the_four_class_cloud_reference_uses_the_active_class_ids():
    expected = PROJECT_ROOT / 'golden/expected'
    new = json.loads((expected / 'cloud_rfdetr-nano_four_class.json').read_text())
    old = json.loads((expected / 'cloud_rfdetr-nano.json').read_text())
    boxes = [d for item in new.values() for d in item['detections']]
    assert set(new) == set(old) and boxes
    assert all(CLASS_NAMES[d['class_id']] == d['class'] for d in boxes)
    assert len(boxes) == sum(d['class'] != 'Pillar' for item in old.values() for d in item['detections'])
