# %%
from ast import arg
from math import isclose
import os
import sys
from glob import glob
from dataclasses import dataclass
import hdf5plugin
from matplotlib import pyplot as plt
from matplotlib.style import available
from tqdm import tqdm
from typing import Dict, List, Tuple, Iterable
from typing import SupportsFloat as Numeric
import argparse
from pathlib import Path
import re

from time import perf_counter_ns

import numpy as np
import xarray as xr
from sza import solar_zenith_angle
from itertools import chain
from datetime import datetime
from pytz import timezone, UTC

xr.set_options(netcdf_engine_order=["h5netcdf", "netcdf4", "scipy"])

LOCALPATH = os.path.dirname(os.path.realpath(__file__))
sys.path.append(os.path.join(LOCALPATH))
from l2_converter.l2_helper_functions import get_feature_bounds
from util_functions import apply_alignment, apply_solar_subtraction

# %%


def str2bool(value: str) -> bool:
    if value.lower() in ('true', '1', 't', 'y', 'yes'):
        return True
    elif value.lower() in ('false', '0', 'f', 'n', 'no'):
        return False
    raise ValueError("Invalid boolean value: {}".format(value))


def rms_func(data, axis=None):
    return np.sqrt(np.nansum(data**2, axis=axis))


def find_peak_wavelength(ds: xr.DataArray, sza_cutoff: float = 108) -> float:
    try:
        # nighttime, skip daytime
        ds = ds.where(ds.sza > sza_cutoff, drop=True)
    except:
        pass
    b = ds.intensity.sum('za', skipna=True).mean('tstamp')
    return float(b.idxmax('wavelength').values)


# def get_win_from_fn(fn: str | Path) -> str:
#     if isinstance(fn, str):
#         fn = Path(fn)
#     return fn.stem.split('_')[-1].split('[')[0]


def get_win_from_fn(fn: str | Path) -> str:
    if isinstance(fn, str):
        fn = Path(fn)
    return str(re.findall(r"\d+", fn.stem)[-2])

def get_date_from_fn(fn: str | Path) -> str:
    if isinstance(fn, str):
        fn = Path(fn)
    return str(re.findall(r"\d+", fn.stem)[-3])

# def get_date_from_fn(fn: str | Path) -> str:
#     if isinstance(fn, str):
#         fn = Path(fn)
#     return fn.stem.split('_')[-2]


# %% Parser arguments

# %%
# %%

@dataclass
class L2Config:
    """config dataclass object for level 2 conversion
    Arguments:
        rootdir: Root directory of L1C data
        destdir: Root directory where L2 data will be stored.
        dest_prefix: Prefix of the saved L2 data filename.
        overwrite: If True, overwrites existing file. If false, skips processing if file exists. Defaults to False.
        zabinsize: Binsize of Zenith Angle (za | y-axis) in deg. Defaults to 1.5 deg.
        windows: Window(s) to process (list of str i.e. "1235", "3456"). Defaults to None, which processes all available windows.
        dates: Dates to process in the format YYYYMMDD  (list seperated by commas). Defaults to None, which processes all available dates.
        obs_location: Latitude (deg) Longitude (deg) Elevation (m) of the observation site.
        soldir: Directory path for Solar Spectra l1c file (.nc). If None, skips daytime data processing and sets daytime line brightness to nan.

    """    
    rootdir: str | Path
    destdir: str | Path
    dest_prefix: str
    overwrite: bool
    zabinsize: float
    windows: List[str]
    dates: List[str]
    obs_location: Tuple[float, float, float]
    soldir: str | Path | None = ''
    save: bool = True
    rel_height: float = 0.95  # peak_widths rel_height for the line window. 0.8 captured ~93-97% of the line flux; 0.95 captures ~99.9% (6300, 20251117)
    bgoffset: float = 0.01  # nm gap between line window and background windows


def bin_za_mean(ds: xr.Dataset, nbin: int) -> xr.Dataset:
    """Bin over za by AVERAGING (each L1C pixel is already a radiance, so a sum over rows would
    multiply the brightness by nbin).

    intensity, cal_err : mean over valid rows (cal_err is a fully correlated systematic, so it
                         averages linearly like the intensity)
    noise              : sqrt(sum sigma_i^2) / N_valid   (independent random errors of a mean)
    """
    valid = ds.intensity.notnull()
    out = ds.coarsen(za=nbin, boundary='trim').mean(skipna=True)  # type: ignore
    nvalid = valid.coarsen(za=nbin, boundary='trim').sum()
    var_sum = (ds.noise.where(valid) ** 2).coarsen(za=nbin, boundary='trim').sum(skipna=True)  # type: ignore
    out['noise'] = np.sqrt(var_sum) / nvalid.where(nvalid > 0)
    out['noise'].attrs = ds.noise.attrs
    return out


def integrate_window(nds: xr.Dataset, start: float, end: float) -> Dict[str, xr.DataArray]:
    """Integrate a spectral window over wavelength (per-nm radiance -> radiance).

    Returns per-pixel-mean quantities as well, so windows with different pixel counts can be compared:
        I     = sum(I_i) * dwl                (radiance in window)
        sigma = sqrt(sum sigma_i^2) * dwl     (independent random)
        cal   = sum(cal_i) * dwl              (fully correlated -> linear)
        npix  = number of valid wavelength pixels
    All-NaN windows give NaN (min_count=1), not 0.
    """
    sub = nds.sel(wavelength=slice(start, end))
    dwl = float(np.mean(np.diff(nds.wavelength)))  # nm
    valid = sub.intensity.notnull()
    out = {
        'I': sub.intensity.sum('wavelength', skipna=True, min_count=1) * dwl,
        'sigma': np.sqrt((sub.noise.where(valid) ** 2).sum('wavelength', skipna=True, min_count=1)) * dwl,
        'npix': valid.sum('wavelength'),
    }
    if 'cal_err' in sub:
        out['cal'] = sub.cal_err.where(valid).sum('wavelength', skipna=True, min_count=1) * dwl
    return out



def l1c_to_l2_converter(win: str, date: str, config: L2Config, root_glob: str = '') -> xr.Dataset | None:
    # LOCATION
    LOCATION = {
        'lat': float(config.obs_location[0]),
        'lon': float(config.obs_location[1]),
        'elev': float(config.obs_location[2])
    }

    yymm = datetime.strptime(date, '%Y%m%d').strftime('%Y%m')
    outfn = Path(config.destdir).joinpath(
        yymm, f"{config.dest_prefix}_{date}_{win}.nc")
    outfn.parent.mkdir(parents=True, exist_ok=True)

    # check overwrite
    if outfn.exists() and config.overwrite:
        outfn.unlink()
        print(f'{outfn} removed, overwriting...')
    elif outfn.exists() and not config.overwrite:
        print(f'{outfn} exists, skipping...')
        return None

    # get data files for this window and date
    fnames = sorted(Path(config.rootdir).glob(root_glob + f'*{date}*{win}*.nc'))

    # initialize
    ds = xr.open_mfdataset(fnames, combine='by_coords')
    nds = ds.copy()
    wl = int(win)/10  # wavelength in nm

    # add sza TO SZA
    nds['sza'] = ('tstamp', [solar_zenith_angle(t, lat=LOCATION['lat'],
                  lon=LOCATION['lon'], elevation=LOCATION['elev']) for t in ds.tstamp.values])
    nds.sza.attrs = {'units': 'deg', 'long_name': 'Solar Zenith Angle'}

    # calc feature bounds
    astro_twilight = 90 + 6  # deg
    wlslice = slice(wl - 0.1, wl + 0.1)
    da = nds.where(nds.sza > astro_twilight, drop=True)  # nighttime only
    da = da.intensity.sel(wavelength=wlslice).sum(dim='tstamp', skipna=True)
    bdict = get_feature_bounds(
        win, da, bgoffset=config.bgoffset, prominence=0.5, rel_height=config.rel_height, returnfullds=False)
    del da
    if bool(np.isnan([v for k, v in bdict.items()]).any()):  # type: ignore
        raise ValueError(
            f'Could not find feature bounds for window {win} on date {date}. Check data quality or adjust get_feature_bounds parameters.')

    ################## l2 PROCESSING #############################

    #### PREPRING DATASET ##########
    # 1. remove kunnecesarry variables, add them back to final ds
    xlims = [val for key, val in bdict.items()]
    wlslice = slice(min(xlims), max(xlims))
    nds = nds.sel(wavelength=wlslice)
    sza = nds.sza
    exposure = nds.exposure
    ccdtemp = nds.ccdtemp
    nds = nds.drop_vars(['exposure', 'ccdtemp'])

    # 2. bin data along za: MEAN, not sum (B1). round, not ceil: 0.25/0.0323 = 7.7 -> 8 rows.
    ZABINSIZE = max(1, int(round(config.zabinsize / abs(np.mean(np.diff(nds.za.values))))))
    nds = bin_za_mean(nds, ZABINSIZE)

    # 3. separate daytime and nighttime data
    civil_twilight = 90 + 6  #deg
    # sza > twilight_cutoff is night, sza <= twilight_cutoff is day
    daytime_sza_cutoff = civil_twilight
    dayds = nds.where(nds.sza <= daytime_sza_cutoff, drop=True)
    nightds = nds.where(nds.sza > daytime_sza_cutoff, drop=True)

    # 4. process daytime data if solar dir is provided
    if config.soldir is not None:
        # get solar data file for this window and date
        solar_fnames = sorted(Path(config.soldir).glob(f'*{win}*.nc'))
        solards = xr.open_mfdataset(solar_fnames, combine='by_coords')
        solards = solards.sel(wavelength=wlslice)
        solards = solards.drop_vars(['exposure', 'ccdtemp', 'za'])
        # bin solar data along za: mean for intensity, sqrt(sum sigma^2)/N for noise (A7)
        solards = bin_za_mean(solards, ZABINSIZE)
        # time mean of the solar reference: noise of a MEAN, sqrt(sum sigma^2)/N_t
        nt = solards.intensity.notnull().sum('tstamp')
        solar_noise = np.sqrt((solards.noise.where(solards.intensity.notnull()) ** 2).sum('tstamp')) / nt.where(nt > 0)
        solards = solards.mean('tstamp', skipna=True)
        solards['noise'] = solar_noise
        intensity_attrs = dayds.intensity.attrs
        noise_attrs = dayds.noise.attrs

        # do solar subtraction to extract emission spectra
        # 1.  match peaks of both spectra
        a = apply_alignment(solards, dayds.copy(), -0.015)
        solards['intensity'] = a.mean('tstamp', skipna=True)
        # 2. scale solar spectra to the sky continuum (sf, per wavelength)
        # 3. subtract: E = sky - sf*sol  (B5; was sky/sf - sol)
        s, sf = apply_solar_subtraction(solards, dayds)
        sol_noise = solards.noise.expand_dims(tstamp=dayds.tstamp)
        dayds['noise'] = np.sqrt(dayds.noise ** 2 + (sf * sol_noise) ** 2)
        if 'cal_err' in dayds:
            # sky and solar reference share the same calibration -> fully correlated: δE = δsky - sf·δsol
            if 'cal_err' in solards:
                dayds['cal_err'] = np.abs(dayds.cal_err - sf * solards.cal_err.expand_dims(tstamp=dayds.tstamp))
            else:
                dayds['cal_err'] = dayds.cal_err * np.nan
        dayds['intensity'] = s
        dayds.intensity.attrs  = intensity_attrs
        dayds.noise.attrs  = noise_attrs
    else:
        print('No solar directory provided. Skipping daytime data processing.')
        # # if no solar subtraction, set daytime data to nan
        dayds.intensity.data = np.full(dayds.intensity.shape, np.nan)
        dayds.noise.data = np.full(dayds.noise.shape, np.nan)
        if 'cal_err' in dayds:
            dayds.cal_err.data = np.full(dayds.cal_err.shape, np.nan)

    # 5. reconstruct the full dataset
    del nds
    nds = xr.concat([dayds, nightds], dim='tstamp')
    nds = nds.sortby('tstamp')
    nds.intensity.attrs = ds.intensity.attrs
    nds.noise.attrs = ds.noise.attrs
    # del dayds, nightds

    #### line brightness calculation ##########

    # 1. background: mean per-pixel level of the two background windows, scaled to the line
    #    window's pixel count (identical to (B1+B2)/2 when all windows have equal pixel counts,
    #    robust when they differ by a pixel).
    units = nds.intensity.attrs['units'].replace('nm', '').replace('/.', '').rstrip('/.')
    has_cal = 'cal_err' in nds
    line = integrate_window(nds, bdict['start'], bdict['stop'])
    b1 = integrate_window(nds, bdict['b1_start'], bdict['b1_end'])
    b2 = integrate_window(nds, bdict['b2_start'], bdict['b2_end'])
    nbg = b1['npix'] + b2['npix']
    scale = line['npix'] / nbg.where(nbg > 0)  # (line pixels) / (all background pixels)
    bg = (b1['I'] + b2['I']) * scale                                 # background inside line window
    bg_err = np.sqrt(b1['sigma'] ** 2 + b2['sigma'] ** 2) * scale    # random, independent windows
    # 2. line minus background
    L = line['I'] - bg
    L_err = np.sqrt(line['sigma'] ** 2 + bg_err ** 2)                # random errors add in quadrature

    out_vars = {
        f'{win}': (L, {
            'units': units,
            'description': f'Line brightness of {wl} nm feature after background subtraction'}),
        f'{win}_err': (L_err, {
            'units': units,
            'description': f'1-sigma random (photon + read + dark) uncertainty in line brightness of {wl} nm feature after background subtraction. Independent between time samples.'}),
        'bg': (bg, {
            'units': units,
            'long_name': 'Mean Background Brightness',
            'description': 'Background (mean of the two background windows) integrated over the width of the line window'}),
        'bg_err': (bg_err, {
            'units': units,
            'long_name': 'Mean Background Brightness Error',
            'description': '1-sigma random uncertainty of bg, assuming independent pixels. Under-estimates the true scatter of bg by ~1.3-1.5x because the detector read noise has a row-correlated component (detector rows run along wavelength). That component cancels in the line - bg difference, so the line error is unaffected.'}),
    }
    if has_cal:
        # calibration error is fully correlated between line and background windows (same k map),
        # so it propagates LINEARLY: δ(L - B) = δL - δB
        bg_cal = (b1['cal'] + b2['cal']) * scale
        out_vars[f'{win}_cal_err'] = (np.abs(line['cal'] - bg_cal), {
            'units': units,
            'description': f'1-sigma calibration (systematic) uncertainty of {win}. Fully correlated in time and za: do NOT add in quadrature when averaging over time; add in quadrature with {win}_err only for a single sample.'})
        out_vars['bg_cal_err'] = (np.abs(bg_cal), {
            'units': units,
            'description': '1-sigma calibration (systematic) uncertainty of bg'})
    saveds = xr.Dataset({k: v[0].assign_attrs(v[1]) for k, v in out_vars.items()})

    if config.soldir is None: # make sure the daytime data is nan if no solar data provided
        isnight = xr.DataArray(sza.values > daytime_sza_cutoff, dims='tstamp', coords={'tstamp': sza.tstamp})
        for v in list(saveds.data_vars):
            saveds[v] = saveds[v].where(isnight)

    saveds = saveds.assign_coords(
        dict(
            sza=('tstamp', sza.values, sza.attrs),
            ccdtemp=('tstamp', ccdtemp.values, ccdtemp.attrs),
            exposure=('tstamp', exposure.values, exposure.attrs),
        ))

    saveds = saveds.assign_coords(
        dict(
            daybool=xr.where(saveds.sza < daytime_sza_cutoff, 1, 0))
    )
    saveds.daybool.attrs = dict(
        unit='Bool',
        description=f'True(1) if its daytime, False(0) if its nighttime. Determined using twilight cutoff {daytime_sza_cutoff} deg.')

    attrs = {k: v for k, v in ds.attrs.items() if k not in [
        'Description', 'note']}
    saveds.attrs = attrs
    saveds.attrs['Description'] = 'HMSAO data'
    saveds.attrs['DataProcessingLevel'] = 'L2 - Line Brightness Data'
    saveds.attrs['FileCreationDate'] = datetime.now().strftime(
        "%m/%d/%Y, %H:%M:%S EDT")
    saveds.attrs['Location'] = f"lat: {LOCATION['lat']} deg, lon: {LOCATION['lon']} deg, elev: {LOCATION['elev']} m"

    if config.save:
        # 3. save dataset
        encoding = {var: hdf5plugin.Zstd(clevel=3)
                    for var in (*saveds.data_vars.keys(), *saveds.coords.keys())}
        print('Saving %s...\t' % (os.path.basename(outfn)), end='')
        sys.stdout.flush()
        tstart = perf_counter_ns()
        saveds.to_netcdf(outfn, encoding=encoding)
        tend = perf_counter_ns()
        print(f'Done. [{(tend-tstart)*1e-9:.3f} s]')
        del saveds, nds, ds
    else:
        return saveds
# %%

def main(config: L2Config):
    """ converts L1C files to L2 files. This includes:
     1. calculating line intensities of each spectral feature.
     2. background subtraction using the defined background windows and calculating background line intensity.
     3. adding new attributes like solar zenith angle, exposure time, ccd temperature, and a boolean for day/night.

    Args:
        config (L2Config): Configuration dataclass for L2 conversion.
            arguments:
                - rootdir: Root directory of L1C data
                - destdir: Root directory where L2 data will be stored.
                - dest_prefix: Prefix of the saved L2 data filename.
                - overwrite: If True, overwrites existing file. If false, skips processing if file exists. Defaults to False.
                - zabinsize: Binsize of Zenith Angle (za | y-axis) in deg. Defaults to 1.5 deg.
                - windows: Window(s) to process (list of str i.e. "1235", "3456"). Defaults to None, which processes all available windows.
                - dates: Dates to process in the format YYYYMMDD  (list seperated by commas). Defaults to None, which processes all available dates.
                - obs_location: Latitude (deg) Longitude (deg) Elevation (m) of the observation site.
                - soldir: Directory path for Solar Spectra l1c file (.nc). If None, skips daytime data processing and sets daytime line brightness to nan.

    Raises:
        ValueError: Invalid boolean value for overwrite argument.
        ValueError: Root directory does not exist or is not a directory.
        ValueError: No L1C files found in root directory or subdirectories.
        ValueError: Solar directory does not exist or is not a directory.
        ValueError: No Solar L1C files found in solar directory or subdirectories.
        ValueError: Could not find feature bounds for a given window and date. Check data quality or adjust get_feature_bounds parameters.  
    """    

    ############## CHECK DIRECTORIES ##############
    # DESTINATION DIR
    if isinstance(config.destdir, str):
        config.destdir = Path(config.destdir)
    config.destdir = config.destdir.expanduser()
    config.destdir.mkdir(parents=True, exist_ok=True)

    # ROOT DIR
    if isinstance(config.rootdir, str):
        config.rootdir = Path(config.rootdir)
    config.rootdir = config.rootdir.expanduser()
    if not config.rootdir.exists():
        raise ValueError(f'Root directory {config.rootdir} does not exist.')
    elif not config.rootdir.is_dir():
        raise ValueError(f'Root path {config.rootdir} is not a directory.')
    # check for data
    root_glob = ''
    l1c_files = sorted(config.rootdir.glob('*.nc'))
    if len(l1c_files) < 1:  # no.nc files in rootdir, check if subdirs havee .nc files
        root_glob = '**/'
        l1c_files = sorted(config.rootdir.glob(root_glob + '*.nc'))
        if len(l1c_files) < 1:  # no .nc files in subdirs either
            raise ValueError(
                f'No L1C files found in root directory {config.rootdir} or subdirectories.')
        else:
            ...  # if subdirs needed, make the list here

    # SOLAR DIR
    if config.soldir == '':
        print('No solar directory provided. No daytime data will be processed.')
        config.soldir = None
    elif isinstance(config.soldir, str):
        config.soldir = Path(config.soldir)
        config.soldir = config.soldir.expanduser()
        if not config.soldir.exists():  # does it exists?
            raise ValueError(f'Solar directory {config.soldir} does not exist.')
        elif not config.soldir.is_dir():  # is it a dir?
            raise ValueError(f'Solar path {config.soldir} is not a directory.')
        else:  # exits and is dir, check for .nc files
            solar_glob = ''
            solar_files = sorted(config.soldir.glob(solar_glob+'*.nc'))
            if len(solar_files) < 1:  # no .nc files in rootdir,  check if subdirs havee .nc files
                solar_glob = '**/'
                solar_files = sorted(config.soldir.glob(solar_glob+'*.nc'))
                if len(solar_files) < 1:  # no .nc files in subdirs either
                    raise ValueError(
                        f'No Solar L1C files found in solar directory {config.soldir} or subdirectories.')
                else:
                    ...  # if subdirs needed, make the list here

    ############## PROCESSING PARAMETERS ##############
    # WINDOWS TO PROCESS
    available_windows = np.unique([get_win_from_fn(f) for f in l1c_files])

    if config.windows == [''] or config.windows is None:
        print('No windows provided. Processing all available windows.')
        valid_windows = available_windows.tolist()
    else:
        valid_windows =list(set(config.windows) & set(available_windows))
    config.windows = valid_windows # reassign to config for later use

    print(f'Processing windows: {config.windows}')

    # DATES TO PROCESS
    all_valid_dates = np.unique([get_date_from_fn(f) for f in l1c_files])
    print(f'Available dates in data: {all_valid_dates}')
    if config.dates == [''] or config.dates is None:
        print('No dates provided. Processing all available dates.')
        valid_dates = all_valid_dates
    else:
        valid_dates = list(set(config.dates) & set(all_valid_dates))
    config.dates = valid_dates  # reassign to config for later use
    print(f'Processing dates: {config.dates}')

    # DESTINATION PREFIX
    # if no prefix provided, use rootdir name
    if config.dest_prefix is None or config.dest_prefix == '':
        dest_prefix = 'hmsao-l2'
        print(
            f'No destination prefix provided. Using default prefix: {dest_prefix}')
    else:
        dest_prefix = config.dest_prefix
        if 'l2' not in config.dest_prefix.lower():
            dest_prefix += '_l2'
    config.dest_prefix = dest_prefix  # reassign to config for later use

    # ZENITH ANGLE BINSIZE
    if config.zabinsize is None:
        config.zabinsize = 1.5
    else:
        config.zabinsize = float(config.zabinsize)

    for win in tqdm(config.windows):
        for date in config.dates:
            l1c_to_l2_converter(win, date, config, root_glob=root_glob)



# %%

if __name__ == '__main__':
    parser = argparse.ArgumentParser(
    description='Convert L1C data (calibrated images) to L2 data (line brightness).')
    parser.add_argument('rootdir',
        metavar='rootdir',
        type=str,
        help='Root directory of L1A data'
    )
    parser.add_argument('destdir',
        metavar='destdir',
        # required = False,
        type=str,
        default=Path.cwd(),
        nargs='?',
        help='Root directory where L1 data will be stored.'
    )
    parser.add_argument('dest_prefix',
        metavar='dest_prefix',
        # required = False,
        type=str,
        default=None,
        nargs='?',
        help='Prefix of the saved L1 data finename.'
    )
    parser.add_argument('--overwrite',
        required=False,
        type=str2bool,
        default=False,
        nargs='?',
        help='If True, overwrites existing file. If false, skips processing if file exists. Defaults to False.'
    )
    parser.add_argument('--zabinsize',
        type=float,
        default=None,
        nargs='?',
        help='bBinsize of Zenith Angle (za | y-axis) in deg. Defaults to 1.5 deg.'
    )
    def list_of_strings(arg: str) -> List[str]:
        return arg.split(',')
    parser.add_argument('--windows',
        # metavar = 'NAME',
        # action='append',
        required=False,
        type=list_of_strings,
        default=None,
        nargs='?',
        help='Window(s) to process (list of str i.e. "1235", "3456").'
    )
    parser.add_argument('--dates',
        required=False,
        type=list_of_strings,
        default=None,
        nargs='?',
        help='Dates to process in the format YYYYMMDD  (list seperated by commas).'
    )
    parser.add_argument('--location',
        required=True,
        type=float,
        nargs=3,
        help='Latitude (deg) Longitude (deg) Elevation (m) of the observation site.'
    )
    parser.add_argument('--soldir',
        required=False,
        type=str,
        default=None,
        nargs='?',
        help='Directory path for Solar Spectra l1c file (.nc).'
    )
    
    args = parser.parse_args()

    config = L2Config(
        rootdir=args.rootdir,
        destdir=args.destdir,
        dest_prefix=args.dest_prefix,
        overwrite=args.overwrite,
        zabinsize=args.zabinsize,
        windows=args.windows,
        dates=args.dates,
        obs_location=tuple(args.location),
        soldir=args.soldir
    )
    main(config)

