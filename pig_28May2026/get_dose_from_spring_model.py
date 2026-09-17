import numpy as np
from scipy.ndimage import uniform_filter
from histotripsy.utils.steeringGenerators import HCP
import matplotlib.pyplot as plt

def id_collapse_simple_plus(nEls=260, sampling_freq=5e6, wf_data=None, ref_wfdata=None, nucIdxs=None, colIdxs=None, method=None, win_size=5):
  '''
  Expects wf_data to be (pulses, elements, samples)
  Expects ref_wfdata to be (pulses, elements, samples)
  '''

  good_els = np.arange(nEls, dtype=int)
  good_els = np.delete(good_els, 37)
  wf_data = wf_data[:,good_els,:]
  if ref_wfdata is not None:
    ref_wfdata = ref_wfdata[:,good_els,:]

  if method == None or method == 'cf':
    num = np.sum(wf_data, axis=1)**2
    denom = np.sum(wf_data**2, axis=1)
    cf = num / denom

    nuc = np.argmax(cf[:, nucIdxs[0]:nucIdxs[1]], axis=1) + nucIdxs[0] # (pulses, )
    col = np.argmax(cf[:, colIdxs[0]:colIdxs[1]], axis=1) + colIdxs[0] # (pulses, )
    lifespans = (col-nuc)/sampling_freq # (pulses, ) -> lifespan in seconds

  elif method == 'cf_smoothed':
    num = np.sum(wf_data, axis=1)**2
    num_smoothed = uniform_filter(num, size=win_size, axes=1)
    denom = np.sum(wf_data**2, axis=1)
    denom_smoothed = uniform_filter(denom, size=win_size, axes=1)
    cf = num_smoothed / denom_smoothed

    nuc = np.argmax(cf[:, nucIdxs[0]:nucIdxs[1]], axis=1) + nucIdxs[0] # (pulses, )
    col = np.argmax(cf[:, colIdxs[0]:colIdxs[1]], axis=1) + colIdxs[0] # (pulses, )
    lifespans = (col-nuc)/sampling_freq # (pulses, ) -> lifespan in seconds

  elif method == 'cf_ref':
    ref_wf = np.mean(ref_wfdata, axis=0) # avg across pulses (eles, samples)
    ref_signal = np.sum(ref_wf, axis=0)**2
    ref_mat = np.full((wf_data.shape[0], len(ref_signal)), ref_signal) # (pulses, samples)
    smooth_ref_mat = uniform_filter(ref_mat, size=win_size, axes=1)
    norm_ref = smooth_ref_mat / np.max(smooth_ref_mat, axis=1).reshape(smooth_ref_mat.shape[0], 1)

    in_phase = np.sum(wf_data, axis=1)**2
    smooth_in_phase = uniform_filter(in_phase, size=win_size, axes=1) # (pulses, samples)
    norm = smooth_in_phase / np.max(smooth_in_phase, axis=1).reshape(smooth_in_phase.shape[0], 1)

    diff = norm - norm_ref
    nuc = np.argmax(diff[:, nucIdxs[0]:nucIdxs[1]], axis=1) + nucIdxs[0]
    col = np.argmax(diff[:, colIdxs[0]:colIdxs[1]], axis=1) + colIdxs[0]
    lifespans = (col-nuc)/sampling_freq # (pulses, ) -> lifespan in seconds

  else:
    print(f'method {method} not supported for finding lifespan')
    return

  return nuc, col, lifespans

def id_collapse_simple_plus_old(nEls=260, sampling_freq=5e6, wf_data=None, ref_wfdata=None, nucIdxs=None, colIdxs=None):
  good_els = np.arange(nEls, dtype=int)
  good_els = np.delete(good_els, 37)

  wf_data = wf_data[:,good_els,:]
  ref_wfdata = ref_wfdata[:,good_els,:]

  num = np.sum(wf_data, axis=1)**2
  denom = np.sum(wf_data**2, axis=1)

  win_size = 10
  smooth_cf = np.zeros((300,wf_data.shape[2]))
  for plsN in range(300):
    smooth_num = uniform_filter(num[plsN], size=win_size)
    smooth_denom = uniform_filter(denom[plsN], size=win_size)

    smooth_cf[plsN] = smooth_num / smooth_denom

  #print(smooth_cf.shape)
  #print(nucIdxs,colIdxs)
  nuc = np.argmax(smooth_cf[:,nucIdxs[0]:nucIdxs[1]],axis=-1)
  col = np.argmax(smooth_cf[:,colIdxs[0]:colIdxs[1]],axis=-1) + colIdxs[0]
  lifespan = (col-nuc) / sampling_freq
  #print(lifespan)

  return nuc, col, lifespan


def build_keqmul(subspring_vol):
  k_sub = subspring_vol**(1/3)
  k_series = k_sub/2
  k_parallel = 2*k_sub
  n_subsprings = np.arange(1, 21)
  s_grid, p_grid = np.meshgrid(n_subsprings, n_subsprings, indexing='ij')
  sN = s_grid.flatten()
  pN = p_grid.flatten()
  spN = sN + pN
  keqmul = (sN*k_series + pN*k_parallel)/spN
  keqmul = keqmul[keqmul<1.0]
  return keqmul

def run_spring_model(binned_collapse_times, binned_pulses, keqmul, smooth_start=False, smooth_end=False, **kwargs):
  RHO_0 = 1000 # density of water: kg/m^3
  P_INF = 101000 # far field pressure: Pa
  RAYLEIGH = 0.91468 # Rayleigh collapse constant

  # Spring model functions
  def getRmax_Rayleigh(ct_max):
    r_max = ct_max / (RAYLEIGH * (RHO_0/P_INF)**0.5)
    return r_max

  def get_k0(r_max, ct_min):
    lhs1 = ct_min / (RAYLEIGH * r_max * RHO_0**0.5)
    p1 = (1/lhs1)**2
    p_bubble = p1 - P_INF
    k0 = p_bubble * (4*np.pi*r_max)
    return k0

  def ct_Rayleigh_k(k0, r_max, plsN, keqmul):
    kplsN = k0 * keqmul[:, np.newaxis]**plsN[np.newaxis, :]
    p1N = P_INF + kplsN / (4*np.pi*r_max)
    ct_keq_plsN = RAYLEIGH * r_max * (RHO_0/p1N)**0.5
    return ct_keq_plsN


  if smooth_start:
    try:
      start_smoothing_pulses = kwargs["start_smoothing_pulses"]
      ct_min = np.mean(np.mean(binned_collapse_times[0:start_smoothing_pulses]))
    except KeyError as e:
      print(str(e))
      print('\nIf using smooth_start, enter X number of pulses to smooth over: start_smoothing_pulses=X\n')
      return
  else:
    ct_min = np.min(binned_collapse_times)

  if smooth_end:
    try:
      end_smoothing_pulses = kwargs["end_smoothing_pulses"]
      ct_max = np.mean(np.mean(binned_collapse_times[-end_smoothing_pulses::]))
    except KeyError as e:
      print(str(e))
      print('\nIf using smooth_end, enter X number of pulses to smooth over: end_smoothing_pulses=X\n')
      return
  else:
    ct_max = np.max(binned_collapse_times)

  r_max = getRmax_Rayleigh(ct_max)
  k0 = get_k0(r_max, ct_min)
  ct_keq_plsN = ct_Rayleigh_k(k0, r_max, binned_pulses, keqmul) # (N_spring, N_binned_pulses)

  return ct_keq_plsN

def get_best_spring(model_outputs, binned_collapse_times, binned_pulses, keqmul, subspring_vol=1.0, weight_val=None, weight_pls=None):
  # N_springs, N_pls = model_outputs.shape
  # original
  # weights = np.ones_like(binned_collapse_times)
  # weights[0:weight_pls] = weight_val

  coeff = 1 + 10*np.exp(-0.5*(binned_pulses - binned_pulses[0]))
  weights = np.ones_like(binned_collapse_times)*coeff
  d = np.diff(binned_collapse_times[1::])
  weights[(binned_collapse_times>100e-6)] = 0
  weights[(np.argwhere(d<10e-6)+2)] = 0
  weights[(np.argwhere(d>50e-6)+2)] = 0

  resid = (model_outputs - binned_collapse_times) * weights
  SSE = np.sum(resid**2, axis=0)

  best_spring = np.argmin(SSE)
  spring_decay = keqmul[best_spring]

  frac1 = subspring_vol * spring_decay**binned_pulses
  #frac2 = spring_decay**binned_pulses
  pred_lifespan = model_outputs[best_spring,:]

  return pred_lifespan, frac1, spring_decay


def get_ppl_dose(lifespan_data, desired_tissue_destroyed=0.95, quantile=0.9, nPulses=300):
  # 1)
  spring_list = build_keqmul(0.95)

  # 2)
  lifespan_data = lifespan_data
  nlocs = lifespan_data.shape[0]
  ppl_calcs = np.zeros((nlocs,2))
  pulses = np.arange(nPulses)
  median_over_Nstart_pulses = 5
  median_over_Nend_pulses = 1

  for loc in range(nlocs):
    cdata = lifespan_data[loc,lifespan_data[loc,:]<100e-6]

    collapse_times = lifespan_data[loc,:]*0.5
    #plt.plot(1e6*collapse_times)
    #plt.show()
    spring_model_output = run_spring_model(collapse_times, pulses, spring_list, smooth_start=True, smooth_end=True, start_smoothing_pulses=median_over_Nstart_pulses, end_smoothing_pulses=median_over_Nend_pulses) 

    # 3) 
    pred_lifespan, volume_remaining_vs_pls, ppl_calcs[loc,0] = get_best_spring(spring_model_output, collapse_times, pulses, spring_list)

    plt.plot(pred_lifespan)
    plt.plot(lifespan_data[loc,:],linestyle='none',marker='.')
    #plt.pause(0.2)
    ppl_calcs[loc,1] = np.emath.logn(ppl_calcs[loc,0], (1-desired_tissue_destroyed))
    #print(ppl_calcs[loc,1])
  plt.show()

  return np.quantile(ppl_calcs[:1],quantile)


def get_applied_ppl_relative_to_declared_ppl(treat_locs, cloud_rad=np.array([0.6,0.6,1.5]), desired_ppl=30):
  x = np.linspace(-np.max(cloud_rad),np.max(cloud_rad),101)
  XX,YY,ZZ = np.meshgrid(x,x,x)
  XX,YY,ZZ = XX.flatten(), YY.flatten(), ZZ.flatten()

  ### get all points in the grid that are within an ellipsoidal bubble's radius
  ellipsoid_normrad = (XX/cloud_rad[0])**2 + (YY/cloud_rad[1])**2 + (ZZ/cloud_rad[2])**2
  idxs = np.argwhere( ellipsoid_normrad <= 1 )[:,0]
  pts = np.array([XX[idxs], YY[idxs], ZZ[idxs]])

  exposure_count = np.zeros(pts[0].shape)

  r = np.linalg.norm(treat_locs,axis=1)
  idx0 = np.argmin(r)
  treat_locs -= treat_locs[idx0,:]
   
  bub_dist = np.sqrt(np.sum((treat_locs-treat_locs[idx0,:])**2,axis=1))
  bubidx0 = np.argsort(bub_dist)
  # this 0.5*treat_locs is to get all bubbles within 2*radii, without breaking ellipsoid eq normalization
  bublim = np.sum((0.5*treat_locs/cloud_rad)**2,axis=1)
  bubidxs = np.argwhere( bublim <= 1 )[:,0] # <= 1 because space was compressed by factor of 2
  good_bubs = treat_locs[bubidxs,:]

  d = 0
  for idx,gb in enumerate(good_bubs):
    d = ((pts[0]-gb[0])/cloud_rad[0])**2+((pts[1]-gb[1])/cloud_rad[1])**2+((pts[2]-gb[2])/cloud_rad[2])**2
    exposure_count[d<=1] += 1

  A = np.sum(exposure_count)/np.size(exposure_count)
  return(A)


def get_treat_locs_and_number_of_sweeps(pt_spacing0 = 0.9, cloud_radii = np.array([0.6,0.6,1.5]), desired_ppl = 30, steering_width=13):
  pspace = pt_spacing0
  num_sweeps = 1000.5
  iters = 0
  while ( ( num_sweeps > 1000 ) or (np.abs((np.rint(num_sweeps)-num_sweeps))>0.01) ) and ( iters < 100 ):
    treat_locs = HCP().genPts(point_spacing=pspace,steering_width=9)
    pspace*=0.999
    ppl_per_sweep = get_applied_ppl_relative_to_declared_ppl(treat_locs,cloud_radii,desired_ppl=30)
    num_sweeps = desired_ppl/ppl_per_sweep
    print("num_sweeps",num_sweeps,"pt_spacing",pspace)
    iters+=1
  
  treat_locs = HCP().genPts(point_spacing=pspace,steering_width=steering_width)

  return int(np.rint(num_sweeps)), ppl_per_sweep, pspace, treat_locs


























