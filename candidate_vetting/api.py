from typing import List, Literal
from astropy.time import Time, TimezoneInfo
from ninja import Router, Schema
from ninja.orm import create_schema

from .vet import GALAXY_CATALOGS, AGN_CATALOGS, PS_CATALOGS, HOST_ASSOC_RADIUS
from .db import jit_disabled

STATIC_CATALOGS_MAP = {
    c.__name__:c for c in GALAXY_CATALOGS + AGN_CATALOGS + PS_CATALOGS
}

router = Router()

@router.get("/cone_search/{catalog_type}")
def cone_search(request, catalog_type:str, ra:float, dec:float, radius:float=2, catalogs:str|None=None):
    """
    Endpoint to perform a cone search against the galaxy, AGN, and/or star catalogs

    *Args*:
    - catalog_type (str): "agn", "galaxy", "star", "all", or "custom". The first three will query the default set of
                          catalogs that TROVE uses. If "custom", set "catalogs" to a comma-separated list of
                          catalog names to query.
    - ra (float):
    - dec (float):
    - radius (float): cone search radius, in arcseconds. Default is 2".
    - catalogs (str): If catalog_type='custom', can pass a custom comma-separated list of strings to query.
                      Options include any class name defined in candidate_vetting/public_catalogs/static_catalogs.py

    
    """

    # validate input
    if catalogs is None and catalog_type == "custom":
        raise ValueError
    
    # first, build the list of catalogs to query
    catmap = {
        "galaxy": GALAXY_CATALOGS,
        "agn": AGN_CATALOGS,
        "star": PS_CATALOGS,
        "custom": [
            STATIC_CATALOGS_MAP[s]
            for s in catalogs.split(",")
            if s in STATIC_CATALOGS_MAP
        ]
    }

    if catalog_type not in catmap:
        raise ValueError
    
    res = []
    for catalog in catmap[catalog_type]:
        cat = catalog()
        catname = str(cat)

        with jit_disabled(cat.catalog_model):
            qs = cat.query(ra, dec, radius)
            cols = list(cat.ogcols)
            rows = list(query_set.values_list(*cols))

            # convert to a dataframe and standardize the column names
            df = pd.DataFrame.from_records(rows, columns=cols)
            df = cat.to_standardized_catalog(df)

        df["catalog"] = cat.__class__.__name__
        res.append(df)

    return pd.concat(res).to_dict(orient="records")

@router.get("/pcc_filter")
def pcc_filter(request, ra:float, dec:float, radius=HOST_ASSOC_RADIUS, catalogs:str|None=None, threshold:float=0.15):
    """
    Run a Pcc filter at transient position ra/dec on catalogs (default to all galaxy catalogs).

    *Args*:
    - ra (float): The RA of the transient
    - dec (float): The declination of the transient
    - catalogs (str): String representations of the galaxy catalogs to crossmatch against.
                      Default is all galaxy and AGN catalogs.
    - threshold (float): The max Pcc, default is 0.15.
    - radius (float): The initial cone search radius in arcseconds to run on the galaxy catalogs
                      before doing Pcc. Default is 5 arcmin.
    """

    if catalogs is None:
        catalogs = GALAXY_CATALOGS
    else:
        catalogs = [
            STATIC_CATALOGS_MAP[c]
            for c in catalogs.split(",")
            if c in STATIC_CATALOGS_MAP
        ]

    res = []
    for catalog in catalogs:
        cat = catalog()
        catname = cat.__class__.__name__
        
        with jit_disabled():
            query_set = cat.pcc_filter(ra, dec, radius=radius, pcc_max=threshold)
            cols = list(cat.ogcols) + ["ang_dist", "pcc"]
            rows = query_set.values_list(*cols)
            df = pd.DataFrame.from_records(rows, columns=cols)
            df = cat.to_standardized_catalog(df)

            # now save the cleaned dataset
            df["catalog"] = catname
            res.append(df)

    return pd.concat(res).to_dict(orient="records")
