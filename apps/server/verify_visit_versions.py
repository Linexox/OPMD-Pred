"""Check saved-version comparisons with an isolated database and fixed predictions."""
import base64
import io
import json
import sys
import tempfile
import uuid
from contextlib import closing
from pathlib import Path

project = Path(__file__).resolve().parents[2]
sys.path[1:1] = [str(project / 'runtime' / name) for name in
                ('binary-research-deps-v3', 'binary-research-deps-v2', 'binary-research-deps')]
import server
from core import Store
from binary_inference import BinaryResearchEngine
from explanation import compare_saved_runs
from fastapi.testclient import TestClient
from PIL import Image


class Predictor:
    supports_cell_images = True
    verified_model_fingerprint = 'a' * 64

    def predict(self, fields, photo, *, cell_images, methylation_genes):
        score = .7 if cell_images else .3
        return dict(status='predicted', probabilities=[1-score, score], prediction=int(score >= .5))


def main():
    checks_root = project / 'outputs/checks'
    checks_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='visit-versions-', dir=checks_root) as directory:
        root = Path(directory)
        engine = BinaryResearchEngine(Predictor(), 'version-test-model')
        with TestClient(server.create_app(root, 'test-only', {}, research_engine=engine)) as client:
            client.headers.update({'Authorization': 'Bearer test-only', 'X-Result-Formats': 'binary-v1'})

            def write(path, body, method='POST'):
                response = client.request(method, path, json=body, headers={'X-Request-Id': uuid.uuid4().hex})
                assert response.status_code == 200, (path, response.status_code, response.text)
                return response.json()

            def save_run(visit, legacy=False):
                with closing(Store(root)) as store:
                    result = engine.predict(store.visit(visit['id']), root)
                    if legacy:
                        result.pop('model_fingerprint', None)
                    store.add_run(visit['id'], visit['revision'], result)
                return result

            pid = write('/api/patients', {'alias': 'version comparison test'})['id']
            pixels = io.BytesIO()
            Image.new('RGB', (256, 256), (120, 90, 150)).save(pixels, 'PNG')
            image = base64.b64encode(pixels.getvalue()).decode()
            photo = write('/api/assets', dict(name='oral.png', kind='photo', data=image))['id']
            cell = write('/api/assets', dict(name='cell.png', kind='cell_image', data=image))['id']
            body = dict(patient_id=pid, scenario='self_check', site='右颊黏膜', visit_date='2026-11-15',
                        photo_id=photo, payload={'dna_count': 3, 'dna_total': 100},
                        methylation_genes={'CDKN2A': 0}, cell_image_ids=[])
            first = write('/api/visits', body)
            save_run(first, legacy=True)
            legacy = client.get('/api/visits/' + first['id'] + '/versions')
            assert legacy.status_code == 200, (legacy.status_code, legacy.text)
            assert legacy.json()[0]['analysis']['result'].get('model_fingerprint') is None
            save_run(first)
            second = write('/api/visits/' + first['id'], dict(body, revision=1,
                           payload={'dna_count': 10, 'dna_total': 100}, cell_image_ids=[cell],
                           methylation_genes={'CDKN2A': 0, 'ZNF582': 1}), 'PATCH')
            save_run(second)
            save_run(second)  # Same revision must not hide an earlier version.
            other = write('/api/visits', dict(body, site='舌背'))
            response = client.get('/api/visits/' + first['id'] + '/versions')
            assert response.status_code == 200, (response.status_code, response.text)
            versions = response.json()
            assert [v['revision'] for v in versions] == [2, 1]
            assert all(v['id'] == first['id'] and v['id'] != other['id'] for v in versions)
            assert versions[1]['payload']['dna_count'] == 3 and versions[0]['payload']['dna_count'] == 10
            assert len(versions[1]['cell_images']) == 0 and len(versions[0]['cell_images']) == 1
            assert versions[1]['methylation_genes'] == {'CDKN2A': 0}
            assert [v['analysis']['revision'] for v in versions] == [2, 1]
            assert versions[1]['analysis']['result']['probabilities'][1] == .3
            assert versions[0]['analysis']['result']['probabilities'][1] == .7
            for version in versions:
                assert client.get('/api/assets/' + version['photo']['id']).content
            assert len(versions[0]['analysis']['result']['model_fingerprint']) == 64
            states = versions[0]['analysis']['result']['model_inputs']['modalities']
            assert states['cell_images']['present'] and states['methylation']['present']
            assert states['methylation']['sha256'] != versions[1]['analysis']['result']['model_inputs']['modalities']['methylation']['sha256']
            # Both new-format analyses can also use the analysis comparison API.
            runs = client.get('/api/visits/' + first['id'] + '/runs').json()
            current_run = next(r for r in runs if r['revision'] == 2)
            comparison = client.get('/api/visits/' + first['id'] + '/run-comparison',
                                    params={'current_run_id': current_run['id']}).json()
            assert comparison['status'] == 'compared', comparison
            assert comparison['previous']['revision'] == 1
            assert any(c['modality'] == 'cell_images' for c in comparison['changed_inputs'])
            different = json.loads(json.dumps(next(r for r in runs if r['revision'] == 1 and r['result'].get('model_fingerprint'))))
            different['result']['model_fingerprint'] = 'b' * 64
            assert compare_saved_runs(current_run, different)['status'] == 'unavailable'
            write('/api/visits/' + second['id'] + '/submissions', {'revision': second['revision']})
            write('/api/visits/' + second['id'] + '/reviews', dict(revision=second['revision'],
                  reviewer='test', feedback='补细胞图', requested_items=['cell_image'], material_note='请补右颊黏膜细胞显微图'))
            task = client.get('/api/patients/' + pid + '/tasks').json()[0]
            submission = write('/api/tasks/' + task['id'] + '/submissions', {})
            linked = client.get('/api/visits/' + submission['id'] + '/versions').json()
            assert linked[0]['id'] == submission['id']
            assert linked[1]['id'] == second['id'] and linked[1]['revision'] == second['revision']
            assert linked[1]['relation'] == 'material_task_source'
            assert all(v['id'] != other['id'] for v in linked)
            assert client.get('/api/visits/not-a-record/versions').status_code == 422
            client.headers.pop('X-Result-Formats')
            assert client.get('/api/visits/' + first['id'] + '/versions').status_code == 409
            print(json.dumps(dict(history_preserved=True, versions_and_scores_matched=True,
                  original_attachments_readable=True, legacy_results_visible=True,
                  cell_and_gene_changes=True, same_revision_runs_excluded=True,
                  supplement_source_linked=True, unrelated_visits_excluded=True)))


if __name__ == '__main__':
    main()
