"""Extract one archival estimator into a new, independent directory."""
from pathlib import Path
import argparse, hashlib, zipfile, shutil
ROOT=Path(__file__).resolve().parents[1]
def export(tag, dest):
    records=ROOT/'evidence/records'
    if dest.resolve()==ROOT or ROOT in dest.resolve().parents:
        raise ValueError('Choose a new directory outside the Lean repository.')
    with zipfile.ZipFile(records/(tag+'.zip')) as source:
        assert source.read('weights.sha')==(ROOT/'weights.sha').read_bytes()
        for fn in source.namelist():
            if dest.resolve() not in (dest/fn).resolve().parents:
                raise ValueError('Unexpected archive member')
        dest.mkdir(parents=True,exist_ok=False)
        source.extractall(dest)
    shutil.copytree(ROOT/'weights',dest/'weights')
    check=(dest/'weights.sha').read_text().splitlines()
    assert len(check)==28
    for line in check:
        ha,fn=line.split('  ',1)
        assert hashlib.sha256((dest/fn).read_bytes()).hexdigest()==ha
    for label in ['lengths','tasks','live']:
        shutil.copyfile(records/(tag+'_'+label+'.csv'),dest/(label+'.csv'))
    (dest/'README.md').write_text(
       '# EvoWorld · 高精度配置存档\n\n'+
       {'single':'单策略均值优先版。保留保守修正，去除信任候选，放宽分量权重上限。PEMS03 水平增加 0.386%。',
        'constrained':'四项平均误差不高于原综合版时的最低 MSE。保留双策略，剩余主预测权重按 3 比 1 分配。',
        'mse':'132 组中 MSE 最低，波形均值轻微回退。保留双策略，剩余主预测权重按 3 比 1 分配。'}[tag]+
       '单独的历史推理快照，共用研究包中的同一批权重。\n\n'
       '九任务历史成绩和逐步长结果见 tasks.csv、lengths.csv。抽样回放对批量记录的差异见 live.csv。PEMS08 最大指标差 0.000103。仅用于旧区间复核。\n\n'
       '请在此目录运行以下命令。需自备列顺序与训练前缀一致的原始数据。\n\n'
       '```sh\npython -B -m evoworld_lean verify\npython -B -m evoworld_lean evaluate --task ETTh1 --input ETTh1.csv --output metrics.csv\n```\n',encoding='utf-8')
    print(dest,'28 verified')
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('tag',choices=['constrained','mse','single'])
    p.add_argument('destination',type=Path)
    a=p.parse_args()
    export(a.tag,a.destination)

