import unittest
from scripts.queue_extraction_after_training import decision
from scripts.prepare_joint10m_extraction import unique_checkpoints


class PosttrainExtractionTests(unittest.TestCase):
    def test_requires_completed_training_and_exited_step(self):
        status=dict(job_id='11531012',run_id='g3lr7ziv',state='running',completed_epochs=29,target_epochs=30)
        args=('11531012','g3lr7ziv','11531012.1')
        self.assertEqual(decision(status,*args,[]),'waiting_for_training')
        status.update(state='complete',completed_epochs=30)
        self.assertEqual(decision(status,*args,['11531012.1']),'waiting_for_training_step_exit')
        self.assertEqual(decision(status,*args,[]),'ready')

    def test_rejects_failed_incomplete_or_wrong_training(self):
        args=('11531012','g3lr7ziv','11531012.1',[])
        base=dict(job_id='11531012',run_id='g3lr7ziv',state='complete',completed_epochs=30,target_epochs=30)
        for change in (dict(state='failed'),dict(completed_epochs=29),dict(run_id='other'),dict(job_id='other')):
            with self.subTest(change=change),self.assertRaises((ValueError,RuntimeError)):
                decision(dict(base,**change),*args)

    def test_duplicate_last_is_omitted_but_distinct_encoder_preserved(self):
        records=[dict(epoch=30,model_sha256='a',path='/ckpts/last.pt'),
                 dict(epoch=30,model_sha256='a',path='/ckpts/epoch_30.pt'),
                 dict(epoch=30,model_sha256='b',path='/ckpts/best.pt'),
                 dict(epoch=5,model_sha256='c',path='/ckpts/epoch_5.pt')]
        selected,aliases=unique_checkpoints(records)
        self.assertEqual(len(selected),3)
        self.assertEqual(len({s['label'] for s in selected}),3)
        self.assertEqual(aliases,[dict(path='/ckpts/last.pt',same_encoder_as='/ckpts/epoch_30.pt',epoch=30)])


if __name__=='__main__': unittest.main()
