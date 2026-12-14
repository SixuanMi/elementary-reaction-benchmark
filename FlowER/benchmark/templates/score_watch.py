import concurrent.futures,json,os,subprocess,sys,time
from pathlib import Path
run=Path(__file__).resolve().parent
meta=json.loads((run/'PREPARATION.json').read_text())
def score(folder):
    env={**os.environ,'SCORE_CHUNK':str(folder)}
    with (folder/'score.log').open('w') as log:
        subprocess.run([sys.executable,str(run/'score_chunk.py')],env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
    return folder.name
def main():
    submitted=set();finished=set();pending={}
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        while len(finished)<meta['chunk_count']:
            for marker in sorted((run/'chunks').glob('*/INFERENCE_COMPLETED.json')):
                folder=marker.parent
                if folder.name not in submitted:
                    submitted.add(folder.name);pending[pool.submit(score,folder)]=folder
            for future in list(pending):
                if future.done():
                    try:finished.add(future.result())
                    except Exception as error:
                        (run/'SCORING_FAILED.json').write_text(json.dumps({'unix':time.time(),'chunk':pending[future].name,'error':repr(error),'inference_may_continue':True},indent=2)+'\n')
                        raise
                    del pending[future]
                    p=run/'score_progress.tmp';p.write_text(json.dumps({'unix':time.time(),'chunks_completed':len(finished),'chunks_total':meta['chunk_count']}));p.replace(run/'score_progress.json')
            if (run/'INFERENCE_FAILED').exists():raise RuntimeError('Inference failed; completed chunks preserved')
            if len(finished)<meta['chunk_count']:time.sleep(5)
    subprocess.run([sys.executable,str(run/'finalize.py')],check=True)
if __name__=='__main__':main()
