import pandas as pd
from ninja import Query, Router
from ninja.errors import HttpError

from .vet import (
    GALAXY_CATALOGS, AGN_CATALOGS, PS_CATALOGS, POINT_SOURCE_CATALOGS, HOST_ASSOC_RADIUS, PCC_THRESHOLD
)
from .db import jit_disabled

STATIC_CATALOGS_MAP = {
    c.__name__:c for c in GALAXY_CATALOGS + AGN_CATALOGS + PS_CATALOGS
}

# the column holding the source name in each point source catalog
PS_NAME_COLUMNS = {catalog: name_col for name_col, catalog in POINT_SOURCE_CATALOGS}

# max cone search radius, in arcseconds, to keep public queries from pulling huge numbers of rows
MAX_RADIUS = 600  # 10 arcmin

router = Router()


def _parse_catalogs(catalogs:str):
    """Convert a comma-separated string of catalog class names into catalog classes"""
    names = [s.strip() for s in catalogs.split(",") if s.strip()]
    unknown = [s for s in names if s not in STATIC_CATALOGS_MAP]
    if unknown or not names:
        raise HttpError(
            400,
            f"Unknown catalog(s) {unknown}. Valid options are: {sorted(STATIC_CATALOGS_MAP)}"
        )
    return [STATIC_CATALOGS_MAP[s] for s in names]


def _to_records(res):
    """Concatenate the per-catalog dataframes and convert to JSON-safe records"""
    if not res:
        return []
    df = pd.concat(res).reset_index(drop=True)
    # NaN is not valid JSON, so replace it with None (null)
    return df.astype(object).where(df.notna(), None).to_dict(orient="records")


@router.get("/cone_search/{catalog_type}")
def cone_search(request, catalog_type:str, ra:float, dec:float,
                radius:float=Query(2, gt=0, le=MAX_RADIUS), catalogs:str|None=None):
    """
    Endpoint to perform a cone search against the galaxy, AGN, and/or star catalogs

    *Args*:
    - catalog_type (str): "agn", "galaxy", "star", "all", or "custom". The first four will query the default set
                          of catalogs that TROVE uses. If "custom", set "catalogs" to a comma-separated list of
                          catalog names to query.
    - ra (float): The central RA of the cone, in degrees
    - dec (float): The central declination of the cone, in degrees
    - radius (float): The cone search radius, in arcseconds. Default is 2", max is 600" (10 arcmin).
    - catalogs (str): Required if catalog_type="custom". A comma-separated list of catalog class names to query
                      (ex. "GladePlus,NedLvs"). Options are any catalog in TROVE's default galaxy, AGN, or star
                      catalog lists (see candidate_vetting/vet.py).

    *Returns*:
    A list of dictionaries, one per catalog source within the cone. Each has the standardized catalog
    columns (e.g. "name", "ra", "dec", "z", "lumdist", "default_mag", ...) plus "offset" (the angular
    separation from ra/dec, in arcseconds) and "catalog" (the name of the catalog the source came from).
    The AsassnVariableStar, Gaiadr3Variable, and ZtfVarStar catalogs aren't standardized, so their
    sources have the catalog's native columns plus "name", "ra", "dec", "offset", and "catalog".
    Missing values are null.

    *Example*:

    DON'T FORGET to change <api_token> to your API token, found on your TROVE user profile page!

    - Galaxies within the default 2" of a position
    ```
    curl -X 'GET' \
    'https://trove.as.arizona.edu/api/catalog/cone_search/galaxy?ra=197.450375&dec=-23.381483' \
    -H 'accept: */*' \
    -H 'Authorization: Bearer <api_token>'
    ```

    - All of the default catalogs (galaxy, AGN, and star) within 10"
    ```
    curl -X 'GET' \
    'https://trove.as.arizona.edu/api/catalog/cone_search/all?ra=197.450375&dec=-23.381483&radius=10' \
    -H 'accept: */*' \
    -H 'Authorization: Bearer <api_token>'
    ```

    - A custom set of catalogs
    ```
    curl -X 'GET' \
    'https://trove.as.arizona.edu/api/catalog/cone_search/custom?ra=197.450375&dec=-23.381483&radius=30&catalogs=GladePlus,NedLvs' \
    -H 'accept: */*' \
    -H 'Authorization: Bearer <api_token>'
    ```
    """

    # first, build the list of catalogs to query
    if catalog_type == "custom":
        if catalogs is None:
            raise HttpError(400, 'catalogs must be provided when catalog_type="custom"')
        catalog_list = _parse_catalogs(catalogs)
    elif catalog_type == "galaxy":
        catalog_list = GALAXY_CATALOGS
    elif catalog_type == "agn":
        catalog_list = AGN_CATALOGS
    elif catalog_type == "star":
        catalog_list = PS_CATALOGS
    elif catalog_type == "all":
        # some catalogs are in multiple lists, so dedupe while preserving order
        catalog_list = list(dict.fromkeys(GALAXY_CATALOGS + AGN_CATALOGS + PS_CATALOGS))
    else:
        raise HttpError(
            400,
            f'Invalid catalog_type "{catalog_type}". Must be one of "galaxy", "agn", "star", "all", or "custom"'
        )

    res = []
    for catalog in catalog_list:
        cat = catalog()

        standardize = hasattr(cat, "to_standardized_catalog")
        if standardize:
            cols = list(cat.ogcols) + ["ang_dist"]
        else:
            # some of the star catalogs don't have a standardized column map,
            # so return all of their native columns instead
            cols = [f.attname for f in cat.catalog_model._meta.concrete_fields] + ["ang_dist"]

        with jit_disabled(cat.catalog_model):
            query_set = cat.query(ra, dec, radius)
            rows = list(query_set.values_list(*cols))

        if not rows:
            continue

        # convert to a dataframe and standardize the column names
        df = pd.DataFrame.from_records(rows, columns=cols)
        if standardize:
            df = cat.to_standardized_catalog(df)
        else:
            df = df.rename(columns={cat.ra_colname: "ra", cat.dec_colname: "dec"})
            df["name"] = df[PS_NAME_COLUMNS[catalog]].astype(str)
        df["offset"] = 3600 * df.ang_dist  # degrees -> arcsec
        df = df.drop(columns="ang_dist")
        df["catalog"] = catalog.__name__
        res.append(df)

    return _to_records(res)

@router.get("/pcc_filter")
def pcc_filter(request, ra:float, dec:float,
               radius:float=Query(HOST_ASSOC_RADIUS, gt=0, le=MAX_RADIUS), catalogs:str|None=None,
               threshold:float=PCC_THRESHOLD):
    """
    Run a probability of chance coincidence (Pcc) filter at transient position ra/dec on the galaxy catalogs,
    to find candidate host galaxies.

    *Args*:
    - ra (float): The RA of the transient, in degrees
    - dec (float): The declination of the transient, in degrees
    - radius (float): The initial cone search radius in arcseconds to run on the galaxy catalogs
                      before doing Pcc. Default is 300" (5 arcmin), max is 600" (10 arcmin).
    - catalogs (str): A comma-separated list of catalog class names to crossmatch against
                      (ex. "GladePlus,NedLvs"). Default is all of TROVE's default galaxy catalogs.
    - threshold (float): The max Pcc to return, default is 0.15.

    *Returns*:
    A list of dictionaries, one per candidate host, sorted by increasing Pcc. Each has the standardized
    catalog columns (e.g. "name", "ra", "dec", "z", "lumdist", "default_mag", ...) plus "pcc",
    "offset" (the angular separation from ra/dec, in arcseconds), and "catalog" (the name of
    the catalog the host came from). Missing values are null.

    *Example*:

    DON'T FORGET to change <api_token> to your API token, found on your TROVE user profile page!

    - Simple
    ```
    curl -X 'GET' \
    'https://trove.as.arizona.edu/api/catalog/pcc_filter?ra=197.450375&dec=-23.381483' \
    -H 'accept: */*' \
    -H 'Authorization: Bearer <api_token>'
    ```

    - With optional parameters
    ```
    curl -X 'GET' \
    'https://trove.as.arizona.edu/api/catalog/pcc_filter?ra=197.450375&dec=-23.381483&radius=60&threshold=0.1&catalogs=GladePlus,NedLvs' \
    -H 'accept: */*' \
    -H 'Authorization: Bearer <api_token>'
    ```
    """

    if catalogs is None:
        catalog_list = GALAXY_CATALOGS
    else:
        catalog_list = _parse_catalogs(catalogs)
        # Pcc needs a magnitude, which some of the star catalogs don't define
        # (some catalogs only set mag_colname at instantiation)
        no_mag = [c.__name__ for c in catalog_list if not getattr(c(), "mag_colname", None)]
        if no_mag:
            raise HttpError(400, f"Pcc can't be computed for catalog(s) without a magnitude column: {no_mag}")

    res = []
    for catalog in catalog_list:
        cat = catalog()

        with jit_disabled(cat.catalog_model):
            query_set = cat.pcc_filter(ra, dec, radius=radius, pcc_max=threshold)
            cols = list(cat.ogcols) + ["ang_dist", "pcc"]
            rows = list(query_set.values_list(*cols))

        if not rows:
            continue

        df = pd.DataFrame.from_records(rows, columns=cols)
        df = cat.to_standardized_catalog(df)
        df["offset"] = 3600 * df.ang_dist  # degrees -> arcsec
        df = df.drop(columns="ang_dist")
        df["catalog"] = catalog.__name__
        res.append(df)

    records = _to_records(res)
    return sorted(records, key=lambda r: r["pcc"])
