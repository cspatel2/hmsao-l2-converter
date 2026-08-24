#%%
from sqlite3.dbapi2 import Timestamp

import numpy as np
from prometheus_client import instance_ip_grouping_key
import xarray as xr
import matplotlib.pyplot as plt
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Any, List, Optional, Self, Tuple, Union, overload, get_args
from typing_extensions import Literal
from dataclasses import asdict, dataclass, field, fields
from scipy.optimize import curve_fit
#%%
InstrVersion = Literal["v1", "v2"]
DataLevel = Literal["l1a", "l1b", "l1c"]

@dataclass
class DataInfo:
    p: Union[Path, str]
    kind: InstrVersion
    level: str
    window: str
    date: str

    def __post_init__(self):
        if len(self.date) != 8:
            raise ValueError(f"Date must be in 'YYYYMMDD' format, got {self.date}.")
        if self.level not in get_args(DataLevel):
            raise ValueError(
                f"Invalid level: {self.level}. Must be one of {get_args(DataLevel)}."
            )
        if self.kind not in get_args(InstrVersion):
            raise ValueError(
                f"Invalid kind: {self.kind}. Must be one of {get_args(InstrVersion)}."
            )
    def _get_files(self) -> List[Path]:
        level = self.level
        version = self.kind
        win = self.window
        if isinstance(self.p, str):
            p = Path(self.p).expanduser()
        else:
            p = self.p.expanduser()

        if level == "l1b" or level == "l1a":
            fns = list(p.glob(f"*{version}/{level}/*/*{self.date}*{win}*.nc"))
        elif level == "l1c":
            fns = list(p.glob(f"*{version}/l1c/*{self.date}*{win}*.nc"))
        else:
            raise ValueError(f"Invalid level: {level}. Must be 'l1a', 'l1b' or 'l1c'.")
        fns.sort()
        return fns
    
    def replace_version_in_path(self, path: Path, new_level: str) -> Path:
        fn = path
        name = fn.stem.split('[')[0]
        nfn = fn.parent /( name + '.nc')
        nfn = Path(str(nfn).replace(f"{self.level}", f"{new_level}"))
        return nfn


    def load(
        self,
        tidx: Optional[Union[datetime, int]] = None,
        za_bin: Optional[int] = None,
        zaidx: Optional[Union[int, float]] = None,
        plot: bool = False,
        plotsave: bool = False,
    ) -> xr.Dataset:
        fns = self._get_files()
        ds = xr.open_mfdataset(fns, combine="by_coords")
        ds = ds.assign_coords(
            {
                "time": (
                    "tstamp",
                    [
                        datetime.fromtimestamp(t, tz=timezone.utc)
                        for t in ds["tstamp"].values
                    ],
                )
            }
        )
        if "param" in list(ds.variables):
            ds = ds.drop_vars("param")


        if tidx := tidx:
            if isinstance(tidx, int):
                ds = ds.isel(time=tidx)
            elif isinstance(tidx, datetime):
                ds = ds.sel(time=tidx, method="nearest")
            else:
                raise ValueError(
                    f"Invalid tidx: {tidx}. Must be an integer index or a datetime object."
                )
        if za_bin := za_bin:
            ds = ds.coarsen(za=za_bin, boundary="trim").sum()  # type: ignore
        ds_plot = ds.copy()
        if zaidx := zaidx:
            if isinstance(zaidx, int):
                ds = ds.isel(za=zaidx)
            elif isinstance(zaidx, float):
                ds = ds.sel(za=zaidx, method="nearest")
            else:
                raise ValueError(
                    f"Invalid zaidx: {zaidx}. Must be an integer index or a float value for nearest selection."
                )
        if plot:
            plt.figure(figsize=(6.4, 4.8), dpi=300)
            id = "countrate" if "countrate" in list(ds.data_vars) else "intensity"

            ds_plot[id].plot() # type: ignore
            plt.axhline(float(ds.za.values), color="red", lw=1, ls="--")
            plt.xlabel(r"Wavelength [$nm$]")
            plt.ylabel(r"Zenith Angle [$^\circ$]")
            dt = datetime.fromtimestamp(float(ds.tstamp.values), tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
            plt.title(f"{dt}")
            plt.show()
            if plotsave:
                savedir = Path("plots")
                savedir.mkdir(exist_ok=True)
                savepath = savedir / f"data_overview_{self.date}_{win}_{zaidx}.png"
                plt.savefig(savepath, dpi=300, bbox_inches="tight")
            
        return ds


#%%
def calc_intensity_by_sum(ds: xr.Dataset) -> Tuple[xr.DataArray, xr.DataArray]:
    da = ds.intensity.sum(dim='wavelength')
    da.attrs['units'] = da.attrs['units'].replace("/nm", "") if "/nm" in da.attrs['units'] else da.attrs['units'].replace(".nm", "")
    errda = np.sqrt((ds.noise**2).sum(dim='wavelength'))
    errda.attrs['units'] = errda.attrs['units'].replace("/nm", "") if "/nm" in errda.attrs['units'] else errda.attrs['units'].replace(".nm", "")
    return da, errda
# %%
def convert_l1_to_l2(ds: xr.Dataset,
                     wlslice: slice | None = None,
                     tsslice: slice | None = None,
                     ) -> xr.Dataset:
    dss = ds.copy()
    dss = dss.drop_vars("time", errors="ignore")  # Drop 'time' dim if it exists, since we have 'tstamp' as coordinate
    if tsslice is not None:
        if isinstance(tsslice.start, datetime):
            tslice = slice(tsslice.start.timestamp(), tsslice.stop.timestamp())
            dss = dss.sel(tstamp = tslice)
        elif isinstance(tsslice.start, int):
            dss = dss.isel(tstamp=tsslice)
        elif isinstance(tsslice.start, float):
            tsslice = slice(tsslice.start, tsslice.stop)
            dss = dss.sel(tstamp=tsslice)
        else:
            raise ValueError(f"Invalid tsslice: {tsslice}. Must be a slice of datetime, int or float.")
        
    if wlslice is not None:
        if isinstance(wlslice.start, float):
            dss = dss.sel(wavelength=wlslice)
        elif isinstance(wlslice.start, int):
            dss = dss.isel(wavelength=wlslice)
        else:
            raise ValueError(f"Invalid wlslice: {wlslice}. Must be a slice of float or int.")


    
    ida, errda = calc_intensity_by_sum(dss)
    l2ds = xr.Dataset(
        {
            "brightness": ida,
            "noise": errda,
        }
    )
    new_attrs = {
        "description": "L2 dataset summed over the whole wavelength range and associated noise (error, root mean square) values.",
    }
    
    new_attrs = {
        "description": "L2 dataset summed over the whole wavelength range and associated noise (error, root mean square) values.",
        "wl_range": f"{dss.wavelength.values.min():0.3f}-{dss.wavelength.values.max():0.3f} nm",
        "ROI": dss.attrs.get("ROI", "Unknown"),
        "slit_size_um": dss.attrs.get("slit_size_um", "Unknown"),
        "DataProcessingLevel": "L2",
        "FileCreationDate": str(datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")).encode('utf-8'),
        "ObservationLocation": dss.attrs.get("ObservationLocation", "Unknown")
    }
    l2ds.attrs  = new_attrs

    return l2ds



#%%
if __name__ == "__main__":
    info = DataInfo(
    p="~/local_data_cedar",
    kind="v2",
    level="l1c",
    window = "7774",
    date="20251116"
    )
    fns = info._get_files()
    print(f"input file: {fns[0].name}")
    outfn = info.replace_version_in_path(fns[0], new_level="l2")
    print(f"save filename: {outfn.stem}")

    # fn = fns[0]
    # parent = str(fn.parent).replace("l1c", "l2")
    # fname = (fn.stem.split('[')[0]).replace('l1c', 'l2') + '.nc'
    # outfn = Path(parent) / fname

    outfn.parent.mkdir(exist_ok=True, parents=True)

    print(f"file to save to: {outfn.parent}")
    t_start = datetime(2025, 11, 16, 17, 0, tzinfo=timezone.utc)
    t_end = t_start + timedelta(hours= 7)
    tslice = slice(t_start.timestamp(), t_end.timestamp())
    print(f"start time: {t_start}\nend time: {t_end}")

    wlslice = slice(782.3, 786.1)
    
    print(f"processing data...")
    ds = info.load(za_bin = None, tidx=None, zaidx=None, plot=False)
    nds = convert_l1_to_l2(ds, wlslice=wlslice, tsslice=tslice) 
    
    print(f"saving to {outfn.stem}...")
    nds.to_netcdf(outfn)
    print(f"Done.")

#%%
