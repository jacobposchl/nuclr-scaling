import csv
from pathlib import Path
import tempfile
import unittest
from scripts.decode_pretrain_eval_cosmos import CLASSES,cosmos_mapping,paper_plan
from scripts.decode_pretrain_eval_regions import DATASETS


class CosmosTests(unittest.TestCase):
    def test_hierarchy_maps_children_not_string_prefixes(self):
        rows=[dict(id=i+1000,acronym=c,structure_id_path=f'/997/8/{i+1000}/') for i,c in enumerate(CLASSES)]
        iso=CLASSES.index('Isocortex')+1000; hpf=CLASSES.index('HPF')+1000
        rows += [dict(id=100,acronym='VISp2/3',structure_id_path=f'/997/8/{iso}/100/'),
                 dict(id=101,acronym='DG',structure_id_path=f'/997/8/{hpf}/101/'),
                 dict(id=102,acronym='VIS_fake_fiber',structure_id_path='/997/9009/102/'),
                 dict(id=0,acronym='void',structure_id_path='')]
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'tree.csv'
            with p.open('w') as f:
                w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
            m=cosmos_mapping(p)
        self.assertEqual(m['VISp2/3'],'Isocortex');self.assertEqual(m['DG'],'HPF')
        self.assertIsNone(m['VIS_fake_fiber']);self.assertIsNone(m['void'])
        for c in CLASSES: self.assertEqual(m[c],c)

    def rows(self):
        result=[]
        for ds in DATASETS:
            for split in ('pretrain','eval') if ds!='VC' else ('pretrain',):
                for c in CLASSES:
                    for n in range(2):
                        result.append(dict(unit_uid=f'{ds}/{split}/{c}/{n}',dataset_id=DATASETS[ds],
                            session_id=f'{ds}/{split}',subject_uid=f'{ds}/{split}',split=split,
                            brain_region=c,firing_rate_hz=1.))
        return result

    def test_fixed_classes_and_eval_independence(self):
        rows=self.rows();m={c:c for c in CLASSES}
        a=paper_plan(rows,m)
        for r in rows:
            if r['split']=='eval' and r['brain_region']=='CB':r['brain_region']='TH'
        b=paper_plan(rows,m)
        self.assertEqual(a['training'],b['training'])
        self.assertEqual(b['training']['IBL']['classes'],list(CLASSES))

    def test_rejects_animal_leakage(self):
        rows=self.rows();rows[-1]['subject_uid']=rows[0]['subject_uid']
        with self.assertRaisesRegex(ValueError,'Animal leakage'):
            paper_plan(rows,{c:c for c in CLASSES})


if __name__=='__main__':unittest.main()
