"""Exercise visit edits and cell-image supplement tasks in an isolated database."""
import argparse
import base64
import io
import json
import sys
import tempfile
import time
import uuid
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--real-model', action='store_true')
    args = parser.parse_args()
    project = Path(__file__).resolve().parents[2]
    runtime = project / 'runtime'
    frozen = project / 'apps/server/binary_runtime'
    sys.path[1:1] = [str(runtime / name) for name in
                    ('binary-research-deps-v3', 'binary-research-deps-v2', 'binary-research-deps')] + [str(frozen)]
    if args.real_model:
        import opmd_pred.model.two_branch_fusion
    import server
    from fastapi.testclient import TestClient
    from PIL import Image

    if args.real_model:
        import torch
        from cell_pretrained_predictor import CellPretrainedPredictor
        from binary_inference import BinaryResearchEngine
        torch.set_num_threads(2)
        predictor = CellPretrainedPredictor(project, device='cpu')
        engine = BinaryResearchEngine(predictor, predictor.model_id)
    else:
        engine = object()  # CRUD-only verification never calls inference.

    check_root = project / 'outputs/checks'
    check_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='visit-edit-', dir=check_root) as directory:
        app = server.create_app(Path(directory), 'test-only', {}, research_engine=engine)
        with TestClient(app) as client:
            client.headers.update({'Authorization': 'Bearer test-only', 'X-Result-Formats': 'binary-v1'})

            def write(path, body, method='POST'):
                response = client.request(method, path, json=body, headers={'X-Request-Id': uuid.uuid4().hex})
                assert response.status_code == 200, (path, response.status_code, response.text)
                return response.json()

            def upload(kind, color):
                data = io.BytesIO()
                Image.new('RGB', (256, 256), color).save(data, format='PNG')
                return write('/api/assets', {'name': kind + '.png', 'kind': kind,
                    'data': base64.b64encode(data.getvalue()).decode()})['id']

            pid = write('/api/patients', {'alias': 'isolated API test'})['id']
            photo = upload('photo', (150, 110, 100))
            cell1 = upload('cell_image', (90, 80, 140))
            cell2 = upload('cell_image', (150, 90, 130))
            body = {'patient_id': pid, 'scenario': 'self_check', 'site': '舌背',
                    'visit_date': '2026-11-15', 'payload': {'dna_count': 16, 'dna_total': 7527},
                    'photo_id': photo, 'cell_image_ids': [cell1, cell2, cell1],
                    'methylation_genes': {'CDKN2A': 0, 'ZNF582': 1}}
            visit = write('/api/visits', body)
            assert len(visit['cell_images']) == 2
            assert visit['methylation_genes'] == body['methylation_genes']
            assert abs(visit['payload']['dna_ratio'] - 16 / 7527) < 1e-12
            edit = {key: value for key, value in body.items() if key not in
                    ('cell_image_ids', 'methylation_genes', 'photo_id')}
            visit = write('/api/visits/' + visit['id'], dict(edit, revision=visit['revision']), 'PATCH')
            assert len(visit['cell_images']) == 2 and visit['methylation_genes']['CDKN2A'] == 0
            asset = client.get('/api/assets/' + visit['cell_images'][0]['id'])
            assert asset.status_code == 200 and len(asset.content) > 0
            visit = write('/api/visits/' + visit['id'], dict(edit, revision=visit['revision'],
                          cell_image_ids=[cell2]), 'PATCH')
            assert len(visit['cell_images']) == 1
            visit = write('/api/visits/' + visit['id'], dict(edit, revision=visit['revision'],
                          cell_image_ids=[]), 'PATCH')
            assert visit['cell_images'] == []
            visit = write('/api/visits/' + visit['id'], dict(edit, revision=visit['revision'],
                          cell_image_ids=[cell1, cell2]), 'PATCH')
            write('/api/visits/' + visit['id'] + '/submissions', {'revision': visit['revision']})
            write('/api/visits/' + visit['id'] + '/reviews', {'revision': visit['revision'],
                  'reviewer': 'test', 'feedback': '补图测试', 'requested_items': ['cell_image'],
                  'material_note': '添加细胞图'})
            task = client.get('/api/patients/' + pid + '/tasks').json()[0]
            submission = write('/api/tasks/' + task['id'] + '/submissions', {})
            submission = write('/api/visits/' + submission['id'], dict(edit,
                               revision=submission['revision'], cell_image_ids=[cell1, cell2]), 'PATCH')
            write('/api/visits/' + submission['id'] + '/submissions', {'revision': submission['revision']})
            assert client.get('/api/patients/' + pid + '/tasks').json()[0]['status'] == 'submitted'
            checks = {'create_edit_preserve_remove_deduplicate': True,
                      'genes_returned_and_preserved': True, 'dna_without_threshold': True,
                      'attachment_download': True, 'cell_supplement_submission': True}
            if args.real_model:
                job = write('/api/visits/' + visit['id'] + '/runs', {'revision': visit['revision']})
                deadline = time.monotonic() + 120
                while time.monotonic() < deadline:
                    result = client.get('/api/runs/' + job['id']).json()
                    if result['status'] not in ('queued', 'running'):
                        break
                    time.sleep(.2)
                assert result['status'] == 'predicted', result
                prediction = result['result']
                assert prediction['model_inputs']['cell_images']['count'] == 2
                assert prediction['present']['dna'] and prediction['present']['methylation']
                assert len(prediction['probabilities']) == 2
                assert len(prediction['model_fingerprint']) == 64
                assert prediction['model_inputs']['modalities']['cell_images']['present']
                original_probability = prediction['probabilities']
                visit = write('/api/visits/' + visit['id'], dict(edit, revision=visit['revision'],
                              methylation_genes={'CDKN2A': 0, 'ZNF582': 0}), 'PATCH')
                job = write('/api/visits/' + visit['id'] + '/runs', {'revision': visit['revision']})
                deadline = time.monotonic() + 120
                while time.monotonic() < deadline:
                    result = client.get('/api/runs/' + job['id']).json()
                    if result['status'] not in ('queued', 'running'):
                        break
                    time.sleep(.2)
                assert result['status'] == 'predicted', result
                versions = client.get('/api/visits/' + visit['id'] + '/versions').json()
                assert versions[0]['analysis']['result']['probabilities'] == result['result']['probabilities']
                assert versions[1]['analysis']['result']['probabilities'] == original_probability
                comparison = client.get('/api/visits/' + visit['id'] + '/run-comparison',
                                        params={'current_run_id': versions[0]['analysis']['id']}).json()
                assert comparison['status'] == 'compared', comparison
                assert next(c for c in comparison['changed_inputs'] if c['modality'] == 'methylation')['kind'] == 'changed'
                checks['real_model_version_comparison'] = True
                checks.update(real_model=prediction['model_id'], probabilities=prediction['probabilities'])
            print(json.dumps(checks, ensure_ascii=False))


if __name__ == '__main__':
    main()
