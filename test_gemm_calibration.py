"""CPU-only regression checks; not a claim of PPU compilation or board execution."""
import importlib.util,json,math,tempfile,unittest,csv
from types import SimpleNamespace
from pathlib import Path
H=Path(__file__).resolve().parent

def load(name):
 spec=importlib.util.spec_from_file_location(name,H/'gemm_calibration'/f'{name}.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
n=load('native');g=load('gemm');report=load('report')
class Tests(unittest.TestCase):
 def test_counts_are_instruction_operand_bytes(self):
  p=dict(blocks=1,warps=16,unroll=1,slots=8,mode=1,height=64,copies=1)
  self.assertEqual(n.work(p)['logical_read_bytes_per_step'],65536)
  p.update(mode=4,copies=4)
  self.assertEqual(n.work(p)['aiu_bytes_per_step'],32768)
 def test_legal_shared_copy_slots_and_stable_ids(self):
  for suite in ['smoke','matrix','contention','all']:
   cases=n.plan(suite,39);self.assertEqual(len(cases),len({c['id'] for c in cases}))
   for c in cases:self.assertLessEqual(c['params']['height']*128*c['params']['copies'],32768)
 def test_mfu_exact_peak(self):
  peak=39*8192*1.3e9/1e12
  us=2*4096**3/(peak*1e6)
  self.assertAlmostEqual(g.rates(4096,4096,4096,us,peak)['mfu'],1)
  self.assertAlmostEqual(g.rates(4096,4096,4096,402.5004377278273,peak)['mfu'],.8221396231354369)
 def test_slope_not_loop_latency(self):
  slope,_,r2=n.linear_fit([(32,5+32*.2),(128,5+128*.2),(512,5+512*.2)])
  self.assertAlmostEqual(slope,.2);self.assertAlmostEqual(r2,1)
 def test_analysis_matches_controls_without_inventing_peak(self):
  with tempfile.TemporaryDirectory() as td:
   dest=Path(td);cases=n.plan('smoke',39)
   for c in cases:
    c['status']='passed'
    for steps in c['steps']:
     with (dest/(c['id']+'-'+str(steps)+'.stdout')).open('w',newline='') as f:
      w=csv.DictWriter(f,fieldnames=['us','local_bytes']);w.writeheader()
      for sample in range(7):w.writerow(dict(us=3 if c['params']['mode']==0 else 3+steps*(c['params']['mode']+1)*.01,local_bytes=0))
   (dest/'manifest.json').write_text(json.dumps(dict(protocol=n.PROTOCOL,binary_sha256='test-binary',clock_mhz=1300,cases=cases)))
   (dest/'pasm-review.json').write_text(json.dumps(dict(protocol=n.PROTOCOL,binary_sha256='test-binary',approved_case_ids=[c['id'] for c in cases],evidence='test fixture')))
   n.analyze(SimpleNamespace(out=dest))
   comparisons=json.loads((dest/'matched_controls.json').read_text())
   self.assertEqual({x['kind'] for x in comparisons},{'read_write_contention','same_vs_distinct'})
   contention=next(x for x in comparisons if x['kind']=='read_write_contention')
   self.assertFalse(contention['empty_control_usable'])
   self.assertIsNone(contention['mixed_over_sum_minus_empty'])
   rows=json.loads((dest/'analysis.json').read_text())
   self.assertTrue(all('effective_throughput_not_automatic_peak' in r['flags'] for r in rows))
   # A rebuild invalidates approval; timing is still retained but rates/claims stop.
   (dest/'pasm-review.json').write_text(json.dumps(dict(protocol=n.PROTOCOL,binary_sha256='different-binary',approved_case_ids=[c['id'] for c in cases],evidence='stale')))
   n.analyze(SimpleNamespace(out=dest))
   rows=json.loads((dest/'analysis.json').read_text())
   self.assertTrue(all(r['logical_read_B_per_cycle'] is None and r['aiu_B_per_cycle'] is None for r in rows))
   self.assertEqual(json.loads((dest/'matched_controls.json').read_text()),[])
 def test_aiu_repeats_every_runtime_batch(self):
  p=dict(blocks=1,warps=8,unroll=4,slots=4,mode=4,height=64,copies=2)
  self.assertEqual(n.work(p)['aiu_bytes_per_step'],4*2*64*128)
  original=n.work(p);p['read_batches']=8
  self.assertEqual(n.work(p)['logical_read_bytes_per_step'],8*original['logical_read_bytes_per_step'])
  self.assertEqual(n.work(p)['aiu_bytes_per_step'],original['aiu_bytes_per_step'])
 def test_followup_plans_and_storage_limits(self):
  sat=n.plan('matrix-saturation',39)
  self.assertEqual(len(sat),120)
  self.assertIn(32,{c['params']['warps'] for c in sat})
  for suite in ('matrix-saturation','balanced-contention','aiu-depth'):
   for c in n.plan(suite,39):
    p=c['params'];w=p['warps'];size=max(16,w)*8192+(0 if w==32 and p['mode']<3 else 32768)
    self.assertLessEqual(size,256*1024)
  self.assertEqual(len(n.plan('balanced-contention',39)),180)
  self.assertEqual(len(n.plan('aiu-depth',39)),63)
 def test_pasm_inventory_rejects_loads_outside_loop(self):
  audit=load('audit_pasm')
  header='.section .text.kernel._Z5probeILi4ELi1ELi64ELi1EEvTEST\n'
  load_line='\ttsm.ld.swzl.b32x4.trans0 vreg[0:3], [sreg1]\n'
  good=header+'BB0_0:\n'+load_line+'\ts.wait tsmcnt(0)\n\ts.cbr.az sreg2, BB0_0\n'
  self.assertTrue(audit.inspect(good)[0]['inventory_passed'])
  bad=header+load_line+'BB0_0:\n\ts.cbr.az sreg2, BB0_0\n'
  self.assertFalse(audit.inspect(bad)[0]['inventory_passed'])
 def test_report_recomputes_mfu_from_samples(self):
  with tempfile.TemporaryDirectory() as td:
   p=Path(td)/'result.json'
   p.write_text(json.dumps(dict(status='passed',case='test',shape=[4096]*3,peak_tflops=415.3344,
                               hot_us=[500,499,501],after_scrub_us=[601,600,599],hot=dict(mfu=999))))
   rows=report.gemm_rows([p]);self.assertAlmostEqual(rows[0]['us'],500)
   self.assertAlmostEqual(rows[0]['MFU_percent'],2*4096**3/500/1e6/415.3344*100)
 def test_acu_requires_complete_call_scope(self):
  with tempfile.TemporaryDirectory() as td:
   p=Path(td)/'calls.csv'
   p.write_text('result_path,sample_id,call_us,thermal,complete_call_verified,evidence\na.json,1,5,cold,false,report\n')
   with self.assertRaises(ValueError):report.acu_rows(p)
 def test_report_does_not_promote_smoke_to_peak(self):
  with tempfile.TemporaryDirectory() as td:
   p=Path(td);c=n.plan('smoke',39)[1]
   (p/'analysis.json').write_text(json.dumps([dict(id=c['id'],params=c['params'],r2=1,
        flags=[],scope='single_CU',logical_read_B_per_cycle=128,aiu_B_per_cycle=0)]))
   row=report.native_rows(p)[0]
   self.assertEqual(row['status'],'LOWER_BOUND_OR_RETEST')
   self.assertIn('plateau_missing',row['reasons'])
 def test_gemm_contract(self):
  for c in g.CASES.values():
   if 'tile' in c:
    self.assertTrue(all(4096%v==0 for v in c['tile']))
    self.assertEqual(c['threads']%32,0)
if __name__=='__main__':unittest.main()
