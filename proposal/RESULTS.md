# Proposal results, scored once

Protocol: [PROTOCOL.md](PROTOCOL.md), committed (`2455c30`) before the code
(`7c146ee`) and before any score. One amendment before any cohort score.
Nothing was retuned afterwards. All variants and both horizons are below.

## Decision

The rule fixed in advance is met on 61 athletes, online: `twin` beats `static`
(median skill +0.145, 55/61) and `static+last`, persistence with the same
information (+0.390, 61/61), both with sign p < 0.0001. **Adopt**, with three limits:

1. **The Kalman filter itself is not what wins.** A moving average of past
   residuals (`static+ewma`) does as well: 33/61, p = 0.61. What wins is reading
   every ride at a given heart rate and duration, and letting form move. The filter
   adds a calibrated interval, not accuracy.
2. **Load adds nothing once form is tracked**: `twin+load` against `twin`, 32/61,
   p = 0.80. It helps only a model whose form cannot move (46/61, p = 0.0001).
3. **One ride says little.** The 90 % interval covers 89.9 % of rides, but its
   median half-width is 16.5 % of power. An alert must rest on the level over
   several rides. Early detection of a drop has not been tested.

These scores use another target than the published ones and are never compared
with +0.339 or with the envelope's R². The bootstrap intervals have not been
checked with placebos here, unlike the published headline.

## Reference athlete

`python proposal/latent_form.py`

```
407 rides, 39 folds, 337 rides predicted; noise sd 9.5 %, drift sd over 28 days 5.7 %

  mode       model   rmse  cover_gauss  half_gauss  cover_scaled  half_scaled
online        twin 10.814        0.902      17.490         0.881       15.942
online      static 11.539        0.902      18.750         0.884       18.473
online   twin+load 10.881        0.905      17.564         0.872       15.948
online static+load 11.513        0.875      18.312         0.864       17.517
online static+last 15.111          NaN         NaN           NaN          NaN
online static+ewma 11.218          NaN         NaN           NaN          NaN
online        last 22.233          NaN         NaN           NaN          NaN
online        ewma 15.798          NaN         NaN           NaN          NaN
online        mean 15.739          NaN         NaN           NaN          NaN
28-day        twin 11.709        0.914      18.983         0.899       17.510
28-day      static 11.649        0.899      18.758         0.875       18.474
28-day   twin+load 11.642        0.911      18.713         0.887       17.189
28-day static+load 11.636        0.872      18.317         0.866       17.523
28-day static+last 15.970          NaN         NaN           NaN          NaN
28-day static+ewma 11.692          NaN         NaN           NaN          NaN
28-day        last 20.542          NaN         NaN           NaN          NaN
28-day        ewma 16.057          NaN         NaN           NaN          NaN
28-day        mean 15.767          NaN         NaN           NaN          NaN 

  mode           a           b  skill  ci_low  ci_high  p_a_better  n_blocks
online        twin      static  0.122   0.005    0.247       0.981        39
online        twin static+last  0.488   0.430    0.536       1.000        39
online        twin static+ewma  0.071   0.001    0.139       0.976        39
online   twin+load        twin -0.012  -0.052    0.032       0.299        39
online static+load      static  0.004  -0.091    0.093       0.536        39
online        twin        last  0.763   0.716    0.806       1.000        39
online        twin        ewma  0.531   0.442    0.618       1.000        39
online        twin        mean  0.528   0.441    0.616       1.000        39
28-day        twin      static -0.010  -0.204    0.172       0.467        39
28-day        twin static+last  0.462   0.241    0.599       1.000        39
28-day        twin static+ewma -0.003  -0.115    0.096       0.498        39
28-day   twin+load        twin  0.011  -0.091    0.096       0.633        39
28-day static+load      static  0.002  -0.102    0.094       0.521        39
28-day        twin        last  0.675   0.597    0.739       1.000        39
28-day        twin        ewma  0.468   0.369    0.568       1.000        39
28-day        twin        mean  0.448   0.332    0.559       1.000        39
```

## Cohort

`python proposal/latent_form.py --cohort data/cache/opendata`

First table: skill of a over b per athlete. Second: median over athletes.

```

  mode           a           b  athletes  median      q1     q3  gain>0  CI>0  CI<0  p_sign
online        twin      static        61  0.1448  0.0710 0.2816      55    30     0  0.0000
online        twin static+last        61  0.3897  0.3519 0.4441      61    59     0  0.0000
online        twin static+ewma        61  0.0056 -0.0187 0.0431      33     9     2  0.6089
online   twin+load        twin        61  0.0021 -0.0107 0.0322      32     9     5  0.7982
online static+load      static        61  0.0450  0.0011 0.1585      46    22     0  0.0001
online        twin        last        61  0.7148  0.6270 0.7808      61    61     0  0.0000
online        twin        ewma        61  0.4849  0.3582 0.6101      61    50     0  0.0000
online        twin        mean        61  0.5898  0.4387 0.6816      61    55     0  0.0000
28-day        twin      static        61  0.0733  0.0082 0.1870      46    15     1  0.0001
28-day        twin static+last        61  0.3271  0.2165 0.4281      59    42     0  0.0000
28-day        twin static+ewma        61 -0.0040 -0.0289 0.0272      26     5     3  0.3057
28-day   twin+load        twin        61 -0.0026 -0.0193 0.0597      30     8     5  1.0000
28-day static+load      static        61  0.0329 -0.0064 0.1340      40    18     1  0.0204
28-day        twin        last        61  0.6584  0.5306 0.7171      61    60     0  0.0000
28-day        twin        ewma        61  0.4543  0.3219 0.5849      60    49     0  0.0000
28-day        twin        mean        61  0.5327  0.3577 0.6140      59    50     0  0.0000

                      rmse  cover_gauss  half_gauss  cover_scaled  half_scaled
mode   model                                                                  
online twin         11.482        0.913      18.305         0.899       16.485
       static       13.330        0.908      20.802         0.893       19.157
       twin+load    11.543        0.915      18.301         0.899       16.379
       static+load  12.026        0.910      19.942         0.893       18.170
       static+last  14.904          NaN         NaN           NaN          NaN
       static+ewma  11.534          NaN         NaN           NaN          NaN
       last         22.252          NaN         NaN           NaN          NaN
       ewma         16.697          NaN         NaN           NaN          NaN
       mean         17.997          NaN         NaN           NaN          NaN
28-day twin         12.172        0.919      20.497         0.896       18.199
       static       13.303        0.905      20.804         0.886       19.157
       twin+load    12.230        0.921      20.459         0.897       18.071
       static+load  12.593        0.904      20.065         0.881       18.221
       static+last  15.255          NaN         NaN           NaN          NaN
       static+ewma  12.207          NaN         NaN           NaN          NaN
       last         21.355          NaN         NaN           NaN          NaN
       ewma         17.298          NaN         NaN           NaN          NaN
       mean         18.172          NaN         NaN           NaN          NaN
```
