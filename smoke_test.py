# -*- coding: utf-8 -*-
"""修正版端到端冒烟测试：使用真实接口名/签名。"""
import sys, traceback, numpy as np, pandas as pd
sys.path.insert(0, '/Users/awzh/Code/遥感地质程序设计')
from rs_geology.core.io.rs_data import RemoteSensingData

results = []
def check(name, fn):
    try:
        r = fn()
        results.append((name, True, r if isinstance(r, str) else 'OK'))
    except Exception as e:
        results.append((name, False, f"{type(e).__name__}: {e}\n{traceback.format_exc()}"))

rs = RemoteSensingData.from_simulated(size=128)

def indices():
    from rs_geology.core.rs_algorithms.indices import compute_index
    for k in ['iron_oxide_1','hydroxyl_clay','clay','ndvi','mndwi','ferrous','aster_alunite','rbd_swir1']:
        compute_index(rs, k)
    return 'all ok'
check("indices", indices)

def crosta():
    from rs_geology.core.rs_algorithms.pca_crosta import crosta_pca
    s, info = crosta_pca(rs, target_band_names=rs.names)
    return f"score={s.shape}"
check("crosta(real sig)", crosta)

def alteration():
    from rs_geology.core.rs_algorithms.alteration import comprehensive_alteration
    iron, hyd, comb = comprehensive_alteration(rs)
    return f"comb={comb.shape}"
check("alteration", alteration)

def lineament():
    from rs_geology.core.rs_algorithms.lineament import lineament_extraction, extract_line_segments
    sk = lineament_extraction(rs, band='B6', method='canny')
    segs = extract_line_segments(sk, min_length=10)
    return f"segs={len(segs)}"
check("lineament", lineament)

def sam():
    from rs_geology.core.rs_algorithms.sam import ppi_endmembers, spectral_angle_mapper
    ems, _ = ppi_endmembers(rs, n_endmembers=3, n_iterations=200)
    ang = spectral_angle_mapper(rs, ems[0])
    return f"angle={ang.shape}"
check("sam", sam)

def continuum():
    from rs_geology.core.rs_algorithms.hyperspectral import continuum_removal, get_spectral_cube
    cube, wl, names = get_spectral_cube(rs)
    cr = continuum_removal(cube, wl)
    return f"cr={cr.shape}"
check("continuum_removal", continuum)

def texture():
    from rs_geology.core.rs_algorithms.texture import texture_features_for_rs
    return f"{texture_features_for_rs(rs, band_name='B4', window_size=7).shape}"
check("glcm_texture", texture)

# 地球化学（真实接口名）
geo = pd.DataFrame({
    'SiO2':[50,55,60,65,70],'TiO2':[1,0.8,0.6,0.5,0.4],'Al2O3':[15,16,15,14,13],
    'Fe2O3':[10,8,6,5,4],'FeO':[2,2,3,2,1],'MnO':[0.15]*5,'MgO':[8,6,4,3,2],
    'CaO':[9,7,5,4,3],'Na2O':[2.5,3,3.5,4,4.5],'K2O':[1,2,3,4,5],'P2O5':[0.2]*5,
    'La':[20,25,30,35,40],'Ce':[40,50,60,70,80],'Y':[20,25,30,35,40],
    'Nb':[10,8,6,4,2],'Rb':[50,40,30,20,10],'Yb':[3,2.5,2,1.5,1],'Ta':[1,0.8,0.6,0.4,0.2],
    'Au_ppm':[0.5,0.4,0.3,0.2,0.1],'x':[1,2,3,4,5],'y':[5,4,3,2,1]})

def ree():
    from rs_geology.core.geochem.ree import ree_pattern, REE_STANDARDIZATIONS
    return ree_pattern(geo, std_name=list(REE_STANDARDIZATIONS.keys())[0])['elements']
check("ree_pattern", ree)

def harker():
    from rs_geology.core.geochem.harker import harker_diagram
    return list(harker_diagram(geo).keys())
check("harker_diagram", harker)

def cipw():
    from rs_geology.core.geochem.cipw import cipw_norm
    return f"{cipw_norm(geo).shape}"
check("cipw_norm(df)", cipw)

def tectonic():
    from rs_geology.core.geochem.tectonic import nb_y_discrimination, rb_yb_ta_discrimination, ta_yb_discrimination
    nb_y_discrimination(geo); rb_yb_ta_discrimination(geo); ta_yb_discrimination(geo)
    return 'all ok'
check("tectonic(3)", tectonic)

def anomaly():
    from rs_geology.core.geochem.anomaly import element_anomaly_stats, enrichment_factor, correlation_matrix
    element_anomaly_stats(geo, ['Au_ppm','La'], method='mean_std', n_std=2.0)
    enrichment_factor(geo, ['La','Ce'], normalize_col='Al2O3')
    correlation_matrix(geo, ['SiO2','MgO','Au_ppm'])
    return 'all ok'
check("anomaly/ef/corr", anomaly)

# 成矿预测
def ml_rf():
    from rs_geology.core.ml.prospectivity import train_prospectivity
    rng = np.random.default_rng(0); n=300
    X = rng.normal(size=(n,5)); y = (X[:,0]+X[:,1]>0).astype(int)
    df = pd.DataFrame(X, columns=[f'f{i}' for i in range(5)]); df['label']=y; df['x']=rng.uniform(0,100,n); df['y']=rng.uniform(0,100,n)
    res = train_prospectivity(df, [f'f{i}' for i in range(5)], 'label', model_key='random_forest', coords_cols=['x','y'])
    return f"auc={res['metrics']['roc_auc']:.3f}"
check("ml_rf", ml_rf)

def ml_xgb():
    from rs_geology.core.ml.prospectivity import train_prospectivity
    rng = np.random.default_rng(1); n=300
    X = rng.normal(size=(n,5)); y = (X[:,0]+X[:,1]>0).astype(int)
    df = pd.DataFrame(X, columns=[f'f{i}' for i in range(5)]); df['label']=y
    res = train_prospectivity(df, [f'f{i}' for i in range(5)], 'label', model_key='xgboost')
    return f"auc={res['metrics']['roc_auc']:.3f}"
check("ml_xgb", ml_xgb)

def ml_wofe():
    from rs_geology.core.ml.weights_of_evidence import wofe_pipeline
    rng = np.random.default_rng(2)
    layers = {f'ev{i}': rng.integers(0,2,(40,40)).astype(np.float32) for i in range(3)}
    dep = rng.integers(0,2,(40,40)).astype(np.float32)
    return f"{wofe_pipeline(layers, dep)['prediction'].shape}"
check("ml_wofe", ml_wofe)

def ml_fuzzy():
    from rs_geology.core.ml.fuzzy_logic import fuzzy_pipeline
    rng = np.random.default_rng(3)
    layers = {f'ev{i}': rng.random((40,40)).astype(np.float32) for i in range(3)}
    # 每个 config 必须带 name（用于回查证据图层），func_type 而非 method
    cfgs = [{'name': f'ev{i}', 'func_type':'linear', 'params':{'a':0.2,'b':0.8,'increasing':False}} for i in range(3)]
    return f"{fuzzy_pipeline(layers, cfgs)['aggregated'].shape}"
check("ml_fuzzy", ml_fuzzy)

def ml_ahp():
    from rs_geology.core.ml.ahp import ahp_pipeline, suggest_comparisons
    rng = np.random.default_rng(4)
    layers = {f'c{i}': rng.random((20,20)).astype(np.float32) for i in range(3)}
    comp = suggest_comparisons(['c0','c1','c2'])  # 字符串键 'c0/c1':1.0
    return f"{ahp_pipeline(['c0','c1','c2'], comp, layers)['favorability'].shape}"
check("ml_ahp(real fmt)", ml_ahp)

def sample_pkg():
    from rs_geology.core.sample_data import generate_sample_data_package
    p = generate_sample_data_package('/Users/awzh/Code/遥感地质程序设计/outputs/sample_pkg')
    return f"pkg={list(p.keys())}"
check("sample_data_package", sample_pkg)

print("="*70)
ok = sum(1 for _,s,_ in results if s)
print(f"PASS {ok}/{len(results)}")
for name, status, detail in results:
    flag = "OK " if status else "FAIL"
    print(f"[{flag}] {name}: {detail if status else detail.splitlines()[0]}")
print("="*70)
for name, status, detail in results:
    if not status:
        print(f"\n--- {name} ---\n{detail}")
