"""
Define the static catalogs for querying
"""
import numpy as np
from astropy import units as u
# from astropy.cosmology import z_at_value
import pandas as pd

from django.db.models import Q, F, Func, Value, IntegerField, Case, When, CharField
from django.db.models.functions import Cast, Concat
from django.conf import settings

from .catalog import StaticCatalog
from .util import (
    PS1_TB18_POINT_SOURCE_THRESHOLD,
    PS1_B21_DECISION_BOUNDARY,
    RADIUS_ARCSEC,
    citation
)
from ..models import (
    AllwiseQ3C,
    AsassnQ3C,
    Cosmicflows4Q3C,
    DelveDr3Q3C,
    DesiSpecQ3C,
    DesiDr1Q3C,
    FermiLatQ3C,
    Gaiadr3VariableQ3C,
    GladePlusQ3C,
    GwgcQ3C,
    Hecate1Q3C,
    Hecate2Q3C,
    LsDr9NorthQ3C,
    LsDr10SouthQ3C,
    MilliquasQ3C,
    NedlvsQ3C,
    Ps1Q3C,
    RomaBzcatQ3C,
    Sdss12PhotozQ3C,
    TwomassQ3C,
    ZtfVarstarQ3C,
    EvccQ3C,
    Lsdr10DoradoQ3C,
    Lsdr10FornaxQ3C,
)


cosmo = settings.COSMO


class _Log10(Func):
    function = "LOG10"
    template = "%(function)s(%(expressions)s)"


LS_MISSING_Z = -99  # Legacy Survey placeholder for an unknown redshift
LS_SPECZ_ERR = 1e-3  # nominal spec-z uncertainty


def _ls_redshifts(df):
    """
    Set the z, z_err, z_neg_err, z_pos_err, and z_type columns for the Legacy
    Survey catalogs, defaulting to the spec-z when available, otherwise using
    the photo-z (median and 68% bounds of the photo-z PDF). Rows with neither
    get NaN redshifts and an empty z_type.
    """
    has_specz = df.z_spec.notna() & (df.z_spec != LS_MISSING_Z)
    has_photz = ~has_specz & df.z_phot_median.notna() & (df.z_phot_median != LS_MISSING_Z)

    df["z"] = np.nan
    df["z_err"] = np.nan
    df["z_neg_err"] = np.nan
    df["z_pos_err"] = np.nan
    df["z_type"] = ""

    df.loc[has_specz, "z"] = df.z_spec[has_specz]
    df.loc[has_specz, ["z_err", "z_neg_err", "z_pos_err"]] = LS_SPECZ_ERR
    df.loc[has_specz, "z_type"] = "spec-z"

    df.loc[has_photz, "z"] = df.z_phot_median[has_photz]
    df.loc[has_photz, "z_err"] = df.z_phot_std[has_photz]
    df.loc[has_photz, "z_neg_err"] = (df.z_phot_median - df.z_phot_l68)[has_photz]
    df.loc[has_photz, "z_pos_err"] = (df.z_phot_u68 - df.z_phot_median)[has_photz]
    df.loc[has_photz, "z_type"] = "photo-z"

    return df


@citation(
    doi=[
        "10.1088/0004-6256/140/6/1868",  # WISE mission
        "10.3847/1538-4365/aaa00a",  # Assef+18 R90 AGN color-magnitude cut
    ],
    ads_bibcode=[
        "2010AJ....140.1868W",
        "2013wise.rept....1C",  # AllWISE explanatory supplement
        "2018ApJS..234...23A",
    ],
    data_url="https://irsa.ipac.caltech.edu/Missions/wise.html",
)
class AllWise(StaticCatalog):
    """
    AllWISE Source Catalog of mid-IR (W1, W2, W3, W4) photometry.
    """

    name = "AllWISE"
    catalog_model = AllwiseQ3C
    colmap = {
        "cntr": "trove_uniq",
        "designation": "name",
        "ra": "ra",
        "dec": "dec",
        "w2mpro": "default_mag",  # Vega mag
    }
    mag_colname = "w2mpro"

    def __init__(self):
        super().__init__()
        self.ogcols += ["w1mpro", "w1snr", "w2snr", "ext_flg", "cc_flags"]  # needed for the AGN color selection
        # the mid-IR photometry the AGN color selection is based on is worth keeping
        # in the standardized dataframe, so add it to the standard column names
        self.colnames |= {"w1", "w2", "w1_w2", "w1_snr"}

    def to_standardized_catalog(self, df):
        df["filter"] = "W2"
        df["w1"] = df.w1mpro.astype(float)  # Vega mags
        df["w2"] = df.w2mpro.astype(float)
        df["w1_w2"] = df.w1 - df.w2
        df["w1_snr"] = df.w1snr.astype(float)
        df = self._standardize_df(df)
        for col in [
            "z", "z_err", "z_neg_err", "z_pos_err",
            "lumdist", "lumdist_err", "lumdist_neg_err", "lumdist_pos_err",
        ]:
            df[col] = np.nan
        df["z_type"] = ""
        df["submitter"] = ""
        return df


@citation(
    doi=["10.1088/0004-637X/788/1/48", "10.1093/mnras/stac3801"],
    ads_bibcode=["2014ApJ...788...48S", "2023MNRAS.519.5271C"],
    version=10,
)
class AsassnVariableStar(StaticCatalog):
    """
    Version X (10) of the ASAS-SN catalog of variable stars; ASAS-SN described
    in Shappee et al 2014
    """

    name = "ASAS-SN X"
    catalog_model = AsassnQ3C


@citation(
    doi=[
        "10.1088/0004-6256/138/2/323",
        "10.1038/s41550-024-02370-0",
        "10.3847/1538-4357/ac94d8",
        "10.1051/0004-6361/202556896",
        "10.1088/1674-4527/ac6416",
        "10.3847/1538-4365/ad409d",
    ],
    ads_bibcode=[
        "2009AJ....138..323T",
        "2024NatAs...8.1610V",
        "2023ApJ...944...94T",
        "2026A%26A...706A.284T",
        "2022RAA....22f5001Z",
        "2024ApJS..272...39W",
    ],
    version=4,
    data_url="https://cdsarc.cds.unistra.fr/viz-bin/cat/J/A+A/706/A284#/browse",
)
class Cosmicflows4(StaticCatalog):
    """
    Cosmicflows 4 catalogue as curated by REGALADE who crossmatched
    with photometry catalogs (which are also included in the citation list)
    """

    name = "Cosmicflows-4"
    catalog_model = Cosmicflows4Q3C
    ra_colname = "raj2000"
    dec_colname = "dej2000"
    mag_colname = "rmag"

    colmap = {
        "cid": "trove_uniq",
        "name": "name",
        "z": "z",
        "dist": "lumdist",  # Mpc
        "e_dist": "lumdist_err",  # Mpc
        "raj2000": "ra",
        "dej2000": "dec",
        "rmag": "default_mag",  # magnitude column to use for pcc
    }

    def to_standardized_catalog(self, df):
        df["lumdist_neg_err"] = df.e_dist
        df["lumdist_pos_err"] = df.e_dist
        
        self.colmap["lumdist_neg_err"] = "lumdist_neg_err"
        self.colmap["lumdist_pos_err"] = "lumdist_pos_err"

        df["z_type"] = "z-ind."
        df["submitter"] = ""

        df["filter"] = "r"
        
        df = self._standardize_df(df)

        return df

@citation(
    doi="10.3847/1538-4365/ac78eb",
    ads_bibcode="2022ApJS..261...38D",
    data_url="https://datalab.noirlab.edu/data/delve",
    version=3,
)
class DelveDr3(StaticCatalog):
    """DECam Local Volume Exploration (DELVE) Data Release 3 catalog"""

    name = "DELVE DR3"
    catalog_model = DelveDr3Q3C
    ra_colname = "ra"
    dec_colname = "dec"
    mag_colname = "mag_auto_r"
    colmap = {
        "coadd_object_id": "trove_uniq",
        "ra": "ra",
        "dec": "dec",
        "mag_auto_r": "default_mag",
        "dnf_z": "z",
        "dnf_zsigma": "z_err",
    }

    def __init__(self):
        # select for g-band magnitudes between 22 and 19
        # see Drlica-Wagner et al. 2022
        self._base_qs = self.catalog_model.objects.filter(
            mag_auto_g__range=(19,22),
        )
        super().__init__()

    def to_standardized_catalog(self, df):
        # TODO: This seems to be the only column that could be a "name" in DELVE,
        # maybe someone else can find something better though?
        df["name"] = df["coadd_object_id"] 
        df["filter"] = "r"
        
        df = self._standardize_df(df)

        df["lumdist"] = cosmo.luminosity_distance(df.z).to(u.Mpc).value
        df["lumdist_err"] = cosmo.luminosity_distance(df.z_err).to(u.Mpc).value
        df["z_neg_err"] = df.z_err
        df["z_pos_err"] = df.z_err
        df["lumdist_neg_err"] = df.lumdist_err
        df["lumdist_pos_err"] = df.lumdist_err
        df["z_type"] = "photo-z"
        df["submitter"] = ""

        return df


@citation(
    doi="10.3847/1538-4365/ac78eb",
    ads_bibcode="2022ApJS..261...38D",
    data_url="https://datalab.noirlab.edu/data/delve",
    version=3,
)
class DelveDr3Galaxy(DelveDr3):
    """DECam Local Volume Exploration (DELVE) Data Release 3 catalog, with
    futher filtering to select for **galaxies**"""

    name = "DELVE DR3"

    # filter based on extendedness parameter from SourceExtractor
    # see Drlica-Wagner et al. 2022
    # extended_coadd: 0 = confident star, 1 = likely star, 2 = likely galaxy, 3 = confident galaxy
    def query(self, ra, dec, radius=RADIUS_ARCSEC):
        query_set = super().query(ra, dec, radius)
        return query_set.filter(ext_coadd__gte=2)


@citation(
    doi="10.3847/1538-4365/ac78eb",
    ads_bibcode="2022ApJS..261...38D",
    data_url="https://datalab.noirlab.edu/data/delve",
    version=3,
)
class DelveDr3Star(DelveDr3):
    """DECam Local Volume Exploration (DELVE) Data Release 3 catalog, with
    futher filtering to select for **stars**"""

    name = "DELVE DR3"

    # filter based on extendedness parameter from SourceExtractor
    # see Drlica-Wagner et al. 2022
    # extended_coadd: 0 = confident star, 1 = likely star, 2 = likely galaxy, 3 = confident galaxy
    def query(self, ra, dec, radius=RADIUS_ARCSEC):
        query_set = super().query(ra, dec, radius)
        return query_set.filter(ext_coadd__lte=1)


@citation(doi="10.3847/1538-3881/ae4c43", ads_bibcode="2026AJ....171..285D")
class DesiDr1(StaticCatalog):
    """
    Data Release 1 of the Dark Energy Spectroscopic Instrument spectroscopic
    redshifts
    """

    name = "DESI DR1"
    catalog_model = DesiDr1Q3C
    ra_colname = "target_ra"
    dec_colname = "target_dec"
    mag_colname = "default_mag"

    def __init__(self):
        self._base_qs = self.catalog_model.objects.filter(
            flux_r__gt=0,  # anything with a negative flux (in the linear nanomaggy unit) can be ignored
            zwarn=0,  # we don't want anything with ZWARN > 0: https://data.desi.lbl.gov/doc/releases/dr1/
            zcat_primary=True,  # only take the best ("primary") redshift for this target
            z__gt=0,  # some z's are negative for some reason
        ).annotate(default_mag=22.5 - 2.5 * _Log10("flux_r"))

        self.colmap = {
            "id": "trove_uniq",
            "desiname": "name",
            "z": "z",
            "zerr": "z_err",
            "target_ra": "ra",
            "target_dec": "dec",
            "default_mag": "default_mag",
        }

        # then, of course, init the super class
        super().__init__()

    def to_standardized_catalog(self, df):
        df = self._standardize_df(df)
        df["lumdist"] = cosmo.luminosity_distance(df.z).to(u.Mpc).value
        df["lumdist_err"] = cosmo.luminosity_distance(df.z_err).to(u.Mpc).value
        df["z_neg_err"] = df.z_err
        df["z_pos_err"] = df.z_err
        df["lumdist_neg_err"] = df.lumdist_err
        df["lumdist_pos_err"] = df.lumdist_err
        df["z_type"] = "spec-z"
        df["submitter"] = ""
        df["filter"] = "r"
        return df


@citation(doi="10.3847/1538-3881/ae4c43", ads_bibcode="2026AJ....171..285D")
class DesiDr1Galaxy(DesiDr1):
    """
    Data Release 1 of the Dark Energy Spectroscopic Instrument spectroscopic
    redshifts, with further filtering to select for **galaxies**
    """

    name = "DESI DR1"

    def query(self, ra, dec, radius=RADIUS_ARCSEC):
        query_set = super().query(ra, dec, radius)
        return query_set.filter(Q(spectype="GALAXY") | Q(spectype="QSO"))


@citation(doi="10.3847/1538-3881/ae4c43", ads_bibcode="2026AJ....171..285D")
class DesiDr1Quasar(DesiDr1):
    """
    Data Release 1 of the Dark Energy Spectroscopic Instrument spectroscopic
    redshifts, with further filtering to select for **quasars**
    """

    name = "DESI DR1"

    def query(self, ra, dec, radius=RADIUS_ARCSEC):
        query_set = super().query(ra, dec, radius)
        return query_set.filter(spectype="QSO")


@citation(doi="10.3847/1538-3881/ae4c43", ads_bibcode="2026AJ....171..285D")
class DesiDr1Star(DesiDr1):
    """
    Data Release 1 of the Dark Energy Spectroscopic Instrument spectroscopic
    redshifts, with further filtering to select for **stars**
    """

    name = "DESI DR1"

    def query(self, ra, dec, radius=RADIUS_ARCSEC):
        query_set = super().query(ra, dec, radius)
        return query_set.filter(spectype="STAR")


class DesiSpec(StaticCatalog):
    name = "DESI spec-z's"
    catalog_model = DesiSpecQ3C
    ra_colname = "target_ra"
    dec_colname = "target_dec"
    mag_colname = "default_mag"

    def __init__(self):
        # flux_r is in nanomaggy
        self._base_qs = self.catalog_model.objects.filter(flux_r__gt=0).annotate(
            default_mag=22.5 - 2.5 * _Log10("flux_r")
        )

        self.colmap = {
            "did": "trove_uniq",
            "targetid": "name",
            "z": "z",
            "zerr": "z_err",
            "target_ra": "ra",
            "target_dec": "dec",
            "default_mag": "default_mag",
        }

        # then, of course, init the super class
        super().__init__()

    def to_standardized_catalog(self, df):
        df = self._standardize_df(df)
        df["lumdist"] = cosmo.luminosity_distance(df.z).to(u.Mpc).value
        df["lumdist_err"] = cosmo.luminosity_distance(df.z_err).to(u.Mpc).value
        df["z_neg_err"] = df.z_err
        df["z_pos_err"] = df.z_err
        df["lumdist_neg_err"] = df.lumdist_err
        df["lumdist_pos_err"] = df.lumdist_err
        df["z_type"] = "spec-z"
        df["submitter"] = ""
        return df


@citation(
    doi="10.1088/0067-0049/215/2/22",
    ads_bibcode="2014ApJS..215...22K",
    data_url="https://doi.org/10.26093/cds/vizier.22150022",
)
class ExtendedVirgoClusterCatalog(StaticCatalog):
    name = "EVCC"
    catalog_model = EvccQ3C
    ra_colname = "ra"
    dec_colname = "dec"
    mag_colname = "rmag"
    colmap = {"eid": "trove_uniq", "evcc": "name", "ra": "ra", "dec": "dec", "rmag": "default_mag"}
    hierarchical_name_columns = ["_ngc", "vcc", "evcc"]

    def to_standardized_catalog(self, df):
        df["filter"] = "r"
        df = self._standardize_df(df)
        df["lumdist"] = 18.
        df["lumdist_neg_err"] = 2.
        df["lumdist_pos_err"] = 4.
        return df

    def _annotate_with_coalesce(self, queryset):

        # we first need to annotate the queryset with a cleaned up NGC column
        queryset = queryset.annotate(_ngc=Concat(Value("NGC"), 'ngc'))

        # then we can do the normal coalesce
        return super(ExtendedVirgoClusterCatalog, self)._annotate_with_coalesce(queryset)


@citation(
    doi=[
        "10.1093/mnras/stae840",              # Smith Castelli et al. 2024 (Fornax literature compilation)
        "10.3847/1538-3881/ab089d",           # Dey et al. 2019 (DESI Legacy Surveys)
        "10.1088/0004-637X/694/1/556", # Blakeslee et al. (2009) Distances
    ],
    ads_bibcode=[
        "2024MNRAS.530.3787S",
        "2019AJ....157..168D",
        "2009ApJ...694..556B"
    ],
    version="DR10",
    data_url="https://www.legacysurvey.org/dr10/catalogs/",
)
class FornaxClusterCatalog(StaticCatalog):
    """
    Fornax cluster galaxies out to 5 Rvir (1,000 galaxies; 235 with radial
    velocities), drawn from the literature compilation of Smith Castelli et al.
    (2024) and cross-matched with DESI Legacy Survey DR10. Every galaxy is
    assigned the cluster distance, (m-M) = 31.51 mag (Blakeslee et al. 2009).
    """

    name = "Fornax"
    catalog_model = Lsdr10FornaxQ3C
    ra_colname = "ra"
    dec_colname = "dec"
    mag_colname = "dered_mag_r"
    colmap = {"ls_id": "trove_uniq", "name": "name", "ra": "ra", "dec": "dec", "dered_mag_r": "default_mag"}
    extra_cols = ["shape_r", "sersic", "shape_e1", "shape_e2", "type", "radvel"]

    def __init__(self):
        super().__init__()
        self.ogcols += self.extra_cols
        self.colnames |= set(self.extra_cols)

    def to_standardized_catalog(self, df):
        df["filter"] = "r"
        df = self._standardize_df(df)
        df["lumdist"] = 20.0
        # Distance from Blakeslee+2009
        # added in quadrature: 0.3Mpc (statistical) 1.4Mpc (systematic) 0.51Mpc (RMS width of the cluster)
        df["lumdist_neg_err"] = 1.51
        df["lumdist_pos_err"] = 1.51
        for col in ["z", "z_err", "z_neg_err", "z_pos_err"]:
            df[col] = np.nan
        df["z_type"] = ""
        df["submitter"] = ""
        return df


@citation(
    doi=[
        "10.1051/0004-6361/202038996",        # Rampazzo et al. 2020 (Dorado I)
        "10.1007/s12036-021-09690-x",         # Rampazzo et al. 2021 (Dorado II)
        "10.1051/0004-6361/202243726",        # Rampazzo et al. 2022 (Dorado III)
        "10.1051/0004-6361/202449441",        # Maccagni et al. 2024
        "10.3847/1538-3881/ab089d",           # Dey et al. 2019 (DESI Legacy Surveys)
    ],
    ads_bibcode=[
        "2020A%26A...643A.176R",
        "2021JApA...42...31R",
        "2022A%26A...664A.192R",
        "2024A%26A...690A..69M",
        "2019AJ....157..168D",
    ],
    version="DR10",
    data_url="https://www.legacysurvey.org/dr10/catalogs/",
)
class DoradoClusterCatalog(StaticCatalog):
    """
    Dorado group galaxies within Rvir (34 galaxies, all with radial velocities),
    assembled from Rampazzo et al. (2020, 2021, 2022) and Maccagni et al. (2024)
    and cross-matched with DESI Legacy Survey DR10. Every galaxy is assigned the
    group distance of 17.69 Mpc (Rampazzo et al. 2020).
    """

    name = "Dorado"
    catalog_model = Lsdr10DoradoQ3C
    ra_colname = "ra"
    dec_colname = "dec"
    mag_colname = "dered_mag_r"
    colmap = {"ls_id": "trove_uniq", "name": "name", "ra": "ra", "dec": "dec", "dered_mag_r": "default_mag"}
    extra_cols = ["shape_r", "sersic", "shape_e1", "shape_e2", "type", "radvel"]

    def __init__(self):
        super().__init__()
        self.ogcols += self.extra_cols
        self.colnames |= set(self.extra_cols)

    def to_standardized_catalog(self, df):
        df["filter"] = "r"
        df = self._standardize_df(df)
        df["lumdist"] = 17.69
        df["lumdist_neg_err"] = 2.
        df["lumdist_pos_err"] = 2.
        for col in ["z", "z_err", "z_neg_err", "z_pos_err"]:
            df[col] = np.nan
        df["z_type"] = ""
        df["submitter"] = ""
        return df



@citation()
class FermiLat(StaticCatalog):
    """
    TODO: Add catalog description
    TODO: Add citation
    """

    catalog_model = FermiLatQ3C


@citation(doi="10.1051/0004-6361/202243940", ads_bibcode="2023A%26A...674A...1G")
class Gaiadr3Variable(StaticCatalog):
    name = "Gaia DR3"
    catalog_model = Gaiadr3VariableQ3C


@citation(doi="10.1093/mnras/stac1443", ads_bibcode="2022MNRAS.514.1403D")
class GladePlus(StaticCatalog):
    name = "GLADE+"
    catalog_model = GladePlusQ3C
    mag_colname = "b" # note that this is actually B-band (not lowercase b!), SQL column names are case insensitive
    hierarchical_name_columns = ["gwgc", "hyperleda", "sdss", "wise", "twomass", "pgc", "gn"]
    
    colmap = {
        "gid": "trove_uniq",
        "name": "name",
        "z_helio": "z",
        "z_err": "z_err",
        "d_l": "lumdist",  # Mpc
        "d_l_err": "lumdist_err",  # Mpc
        "ra": "ra",
        "dec": "dec",
        "b": "default_mag",  # magnitude column to use for pcc
    }

    def __init__(self):
        super().__init__()
        self.ogcols += ["dist_flag"]  # for the z_type column

    def to_standardized_catalog(self, df):

        def _parse_dist_flag_col(row):
            if row.dist_flag == 0:
                return "no dist."
            elif row.dist_flag == 1:
                return "photo-z"
            elif row.dist_flag == 2:
                return "z-ind."
            return "spec-z"

        df["z_type"] = df.apply(_parse_dist_flag_col, axis=1)

        df["filter"] = "B"
        df = self._standardize_df(df)
        df["z_neg_err"] = df.z_err
        df["z_pos_err"] = df.z_err

        lumdist_err = pd.Series(cosmo.luminosity_distance(df.z_err).to(u.Mpc).value, index=df.index)
        df.lumdist_err = df.lumdist_err.fillna(lumdist_err)
        df["lumdist_neg_err"] = df.lumdist_err
        df["lumdist_pos_err"] = df.lumdist_err
        df["submitter"] = ""
        return df


@citation(doi="10.1088/0264-9381/28/8/085016", ads_bibcode="2011CQGra..28h5016W")
class Gwgc(StaticCatalog):
    name = "GWGC"
    catalog_model = GwgcQ3C
    colmap = {
        "gid": "trove_uniq",
        "name": "name",
        "dist": "lumdist",  # Mpc
        "e_dist": "lumdist_err",  # Mpc
        "ra": "ra",
        "dec": "dec",
        "b_app": "default_mag",  # magnitude column to use for pcc
    }
    mag_colname = "b_app"
    mag_ab_offset = -0.09
    
    def to_standardized_catalog(self, df):
        df["filter"] = "B"
        df = self._standardize_df(df)
        df["lumdist_neg_err"] = df.lumdist_err
        df["lumdist_pos_err"] = df.lumdist_err
        df["z_type"] = "spec-z/z-ind."
        df["submitter"] = ""
        return df


@citation(doi="10.1093/mnras/stab1799", ads_bibcode="2021MNRAS.506.1896K")
class Hecate1(StaticCatalog):
    name = "HECATE 1"
    catalog_model = Hecate1Q3C
    mag_colname = "r"
    colmap = {
        "hid": "trove_uniq",
        "objname": "name",
        "d": "lumdist",  # Mpc
        "e_d": "lumdist_err",  # Mpc
        "ra": "ra",
        "dec": "dec",
        "r": "default_mag",  # magnitude to use for pcc
    }

    def __init__(self):
        super().__init__()
        self.ogcols += ["d_lo68", "d_hi68", "dmethod"]

    def to_standardized_catalog(self, df):
        df["lumdist_neg_err"] = df.d - df.d_lo68
        df["lumdist_pos_err"] = df.d_hi68 - df.d

        self.colmap["lumdist_neg_err"] = "lumdist_neg_err"
        self.colmap["lumdist_pos_err"] = "lumdist_pos_err"

        df["z_type"] = df.apply(lambda row: "z-ind." if row.dmethod == "N" else "spec-z", axis=1)

        df["submitter"] = ""
        df["filter"] = "r"
        
        df = self._standardize_df(df)

        return df


@citation(
    doi="10.1093/mnras/stag522",
    ads_bibcode="2026MNRAS.548ag522K",
    version=2,
    data_url="https://cdsarc.cds.unistra.fr/viz-bin/cat/J/MNRAS/548/G522#/article",
)
class Hecate2(StaticCatalog):
    name = "HECATE 2"
    catalog_model = Hecate2Q3C
    ra_colname = "radeg"
    dec_colname = "dedeg"
    mag_colname = "rmag"

    colmap = {
        "hid": "trove_uniq",
        "objname": "name",
        "dist": "lumdist",  # Mpc
        "e_dist": "lumdist_err",  # Mpc
        "radeg": "ra",
        "dedeg": "dec",
        "rmag": "default_mag",  # magnitude to use for pcc
    }

    def __init__(self):
        super().__init__()
        self.ogcols += ["f_dist"]

    def to_standardized_catalog(self, df):
        df["lumdist_neg_err"] = df.e_dist
        df["lumdist_pos_err"] = df.e_dist
        # df["z"] = z_at_value(cosmo.luminosity_distance, ### TODO: I think this my be slow, but HECATEv2 doesn't have z's. Remove?
        #                     df.dist.values * u.Mpc)

        self.colmap["lumdist_neg_err"] = "lumdist_neg_err"
        self.colmap["lumdist_pos_err"] = "lumdist_pos_err"
        # self.colmap["z"] = "z"

        df["z_type"] = df.apply(lambda row: "z-ind." if row.f_dist == 0 else "spec-z", axis=1)

        df["submitter"] = ""

        df["filter"] = "r"
        df = self._standardize_df(df)

        return df


@citation(
    doi=["10.3847/1538-3881/ab089d", "10.1088/1475-7516/2023/11/097"],
    ads_bibcode=["2019AJ....157..168D", "2023JCAP...11..097Z"],
    version="DR9 North",
    data_url=[
        "https://portal.nersc.gov/cfs/cosmo/data/legacysurvey/dr9/north/sweep/9.0/",
        "https://portal.nersc.gov/cfs/cosmo/data/legacysurvey/dr9/north/sweep/9.1-photo-z/",
    ],
)
class LsDr9North(StaticCatalog):
    """
    Northwern sweeps of Data Release 9 of the Legacy Survey, with object
    photo-z's computed following Zhou et al 2023. Spec-z's are used when
    available, otherwise the (median) photo-z.
    """

    name = "LS DR9 North"
    catalog_model = LsDr9NorthQ3C
    dec_colname = "dec"

    def __init__(self):
        # flux_r is in nanomaggy
        self._base_qs = self.catalog_model.objects.filter(
            flux_r__gt=0
        ).exclude(
            type="PSF",
        ).annotate(
            default_mag=22.5 - 2.5 * _Log10("flux_r")
        )

        self.colmap = {
            "lid": "name", # TODO: This col is kinda ugly as a name, but I don't think there is anything better? --Noah
            "ra": "ra",
            "dec": "dec",
            "default_mag": "default_mag",
        }

        self.mag_colname = "default_mag"

        # then, of course, init the super class
        super().__init__()
        self.ogcols += ["z_spec", "z_phot_median", "z_phot_std", "z_phot_l68", "z_phot_u68"]

    def to_standardized_catalog(self, df):
        df = _ls_redshifts(df)

        df["filter"] = "r"
        df = self._standardize_df(df)
        df["lumdist"] = cosmo.luminosity_distance(df.z).to(u.Mpc).value
        df["lumdist_err"] = cosmo.luminosity_distance(df.z_err).to(u.Mpc).value
        df["lumdist_neg_err"] = cosmo.luminosity_distance(df.z_neg_err).to(u.Mpc).value
        df["lumdist_pos_err"] = cosmo.luminosity_distance(df.z_pos_err).to(u.Mpc).value
        df["submitter"] = ""
        return df

    def query(self, ra, dec, radius=RADIUS_ARCSEC):
        query_set = super().query(ra, dec, radius)
        return query_set.exclude(default_mag__lt=18, type="PSF")  # exclude PSF magnitudes that are likely point sources


@citation(
    doi=["10.3847/1538-3881/ab089d", "10.1088/1475-7516/2023/11/097"],
    ads_bibcode=["2019AJ....157..168D", "2023JCAP...11..097Z"],
    version="DR10 South",
    data_url=[
        "https://portal.nersc.gov/cfs/cosmo/data/legacysurvey/dr10/south/sweep/10.1/",
        "https://portal.nersc.gov/cfs/cosmo/data/legacysurvey/dr10/south/sweep/10.1-photo-z/",
    ],
)
class LsDr10South(StaticCatalog):
    """
    Southern sweeps of Data Release 10 of the Legacy Survey, with object
    photo-z's computed following Zhou et al 2023. Spec-z's are used when
    available, otherwise the (median) photo-z.
    """

    name = "LS DR10 South"
    catalog_model = LsDr10SouthQ3C
    dec_colname = "declination"

    def __init__(self):
        # flux_r is in nanomaggy
        self._base_qs = self.catalog_model.objects.filter(
            flux_r__gt=0
        ).exclude(
            mtype="PSF",
        ).annotate(
            default_mag=22.5 - 2.5 * _Log10("flux_r")
        )

        self.colmap = {
            "lid": "name", # TODO: This col is kinda ugly for the name, but I don't think there is anything better? --Noah
            "ra": "ra",
            "declination": "dec",
            "default_mag": "default_mag",
        }

        self.mag_colname = "default_mag"

        # then, of course, init the super class
        super().__init__()
        self.ogcols += ["z_spec", "z_phot_median", "z_phot_std", "z_phot_l68", "z_phot_u68"]

    def to_standardized_catalog(self, df):
        df = _ls_redshifts(df)

        df["filter"] = "r"
        df = self._standardize_df(df)
        df["lumdist"] = cosmo.luminosity_distance(df.z).to(u.Mpc).value
        df["lumdist_err"] = cosmo.luminosity_distance(df.z_err).to(u.Mpc).value
        df["lumdist_neg_err"] = cosmo.luminosity_distance(df.z_neg_err).to(u.Mpc).value
        df["lumdist_pos_err"] = cosmo.luminosity_distance(df.z_pos_err).to(u.Mpc).value
        df["submitter"] = ""
        return df

    def query(self, ra, dec, radius=RADIUS_ARCSEC):
        query_set = super().query(ra, dec, radius)
        return query_set.exclude(
            default_mag__lt=18, mtype="PSF"
        )  # exclude PSF magnitudes that are likely point sources


@citation(doi="10.21105/astro.2308.01505", ads_bibcode="2023OJAp....6E..49F", version=8)
class Milliquas(StaticCatalog):
    """
    Million Quasars Catalog, Version 8
    """

    name = "Milliquas v8"
    catalog_model = MilliquasQ3C

    def __init__(self):
        """Override the StaticCatalog init because Milliquas doesn't come with a
        redshift error column, so we need to make some assumptions
        """

        num_decimal = Func(
            Func(
                Cast(F("z"), CharField()),  # split_part only works with CharField, need to cast first
                Value("."),
                Value(2),
                function="split_part",
                output_field=CharField(),
            ),  # this gets just the decimals of the z field as a string
            function="length",
            output_field=IntegerField(),
        )  # then this counts the number of decimal places

        self._base_qs = self.catalog_model.objects.annotate(
            num_decimal=num_decimal  # this gives a temp row with the number of decimals
        ).annotate(
            z_err=Case(
                When(num_decimal__lte=1, then=F("z") * 0.1),
                When(num_decimal=2, then=F("z") * 0.01),
                default=Value(1e-3),
            ),  # this computes the z_err based on the assumptions outlined in the docs for this catalog
            z_type=Case(When(num_decimal__lte=2, then=Value("photo-z")), default=Value("spec-z")),
        )

        # now that we have these annotations, we can define the colmap
        self.colmap = {
            "mid":"trove_uniq",
            "name": "name",
            "ra": "ra",
            "dec": "dec",
            "z": "z",
            "z_err": "z_err",
            "rmag": "default_mag",  # mag col to use for pcc
        }

        self.mag_colname = "rmag"

        # then, of course, init the super class
        super().__init__()

    def to_standardized_catalog(self, df):
        df["filter"] = "r"
        df = self._standardize_df(df)
        df["z_neg_err"] = df.z_err
        df["z_pos_err"] = df.z_err
        df["lumdist"] = cosmo.luminosity_distance(df.z).to(u.Mpc).value
        df["lumdist_err"] = cosmo.luminosity_distance(df.z_err).to(u.Mpc).value
        df["lumdist_neg_err"] = df.lumdist_err
        df["lumdist_pos_err"] = df.lumdist_err
        df["z_type"] = "spec-z"
        df["submitter"] = ""
        return df


@citation(doi="10.3847/1538-4365/acdd06", ads_bibcode="2023ApJS..268...14C")
class NedLvs(StaticCatalog):
    """
    Local Volume Survey (LVS) of the NASA Extragalactic Database (NED), dominated
    by redshift-independent distances and spectroscopic redshifts of galaxies, with
    some photometric redshifts; acquired 2 June 2025
    """

    name = "NED-LVS"
    mag_colname = "m_j"
    mag_ab_offset = 0.91 # for J-band Vega to AB system
    catalog_model = NedlvsQ3C
    colmap = {
        "id": "trove_uniq",
        "objname": "name",
        "z": "z",
        "z_unc": "z_err",
        "distmpc": "lumdist",  # Mpc
        "distmpc_unc": "lumdist_err",  # Mpc
        "ra": "ra",
        "dec": "dec",
        "m_j": "default_mag",  # use 2MASS J for the Pcc magnitude
    }

    def __init__(self):
        super().__init__()
        self.ogcols += ["distmpc_method", "z_tech"]

    def to_standardized_catalog(self, df):
        def _get_ztype(row):
            if row.distmpc_method == "zIndependent":
                return "z-ind."
            if row.z_tech == "SPEC":
                return "spec-z"
            return "photo-z"

        df["z_type"] = df.apply(_get_ztype, axis=1)

        df["filter"] = "J"
        df = self._standardize_df(df)

        # some rows don't have uncertainty on redshift
        # we can assume these are spec-z's with very small uncertainty
        df["z_err"] = df.z_err.fillna(1e-3)
        df["z_neg_err"] = df.z_err
        df["z_pos_err"] = df.z_err

        lumdist_err = pd.Series(cosmo.luminosity_distance(df.z_err).to(u.Mpc).value, index=df.index)
        # when lumdist_err is NaN is when the z_err column is also NaN
        # so we assume an uncertainty on the distance of ~4.5 Mpc (the conversion
        # from z_err = 1e-3 to Mpc)
        df.lumdist_err = df.lumdist_err.fillna(lumdist_err)
        df["lumdist_neg_err"] = df.lumdist_err
        df["lumdist_pos_err"] = df.lumdist_err

        df["submitter"] = ""

        return df


@citation(
    doi=["10.1088/1538-3873/aae3d9", "10.1093/mnras/staa2587"],
    ads_bibcode=["2018PASP..130l8001T", "2021MNRAS.500.1633B"],
)
class Ps1(StaticCatalog):
    """
    Pan-STARRS 1 Source Types and Redshifts with Machine Learning (PS1-STRM)
    catalogue, which classifies sources as point sources, quasars, or galaxies
    """

    name = "PS1 STRM"
    catalog_model = Ps1Q3C
    colmap = {
        "pid": "trove_uniq",
        "name": "name",
        "ra": "ra",
        "dec": "dec",
        "z_phot": "z",
        "z_err": "z_err",
        "rmeanpsfmag": "default_mag",  # mag col to use for pcc
    }
    mag_colname = "rmeanpsfmag"
    hierarchical_name_columns = ["objname", "objid"]

    def to_standardized_catalog(self, df):
        df["filter"] = "r"
        df = self._standardize_df(df)
        df["z_neg_err"] = df.z_err
        df["z_pos_err"] = df.z_err
        df["lumdist"] = cosmo.luminosity_distance(df.z).to(u.Mpc).value
        df["lumdist_err"] = cosmo.luminosity_distance(df.z_err).to(u.Mpc).value
        df["lumdist_neg_err"] = df.lumdist_err
        df["lumdist_pos_err"] = df.lumdist_err
        df["z_type"] = "photo-z"
        df["submitter"] = ""
        return df


@citation(
    doi=["10.1088/1538-3873/aae3d9", "10.1093/mnras/staa2587"],
    ads_bibcode=["2018PASP..130l8001T", "2021MNRAS.500.1633B"],
)
class Ps1Galaxy(Ps1):
    """
    Pan-STARRS 1 Source Types and Redshifts with Machine Learning (PS1-STRM)
    catalogue, which classifies sources as point sources, quasars, or galaxies,
    selecting for objects with Tachibana & Miller 18 point source
    score < 0.83, Beck+21 prob_galaxy > 0.7, and Beck+21 prob_star < 0.7
    """

    name = "PS1 STRM"

    def query(self, ra, dec, radius=RADIUS_ARCSEC):
        query_set = super().query(ra, dec, radius)
        return query_set.filter(
            Q( # check if it is a galaxy
                ps_score__lt=PS1_TB18_POINT_SOURCE_THRESHOLD,
                prob_galaxy__gt=PS1_B21_DECISION_BOUNDARY,
                prob_star__lt=PS1_B21_DECISION_BOUNDARY,
                rmeanpsfmag__gt=0

            ) |
            Q( # or if it is an AGN (since AGN are galaxies too!)
                prob_galaxy__lt=PS1_B21_DECISION_BOUNDARY,
                prob_star__lt=PS1_B21_DECISION_BOUNDARY,
                prob_qso__gt=PS1_B21_DECISION_BOUNDARY,
                rmeanpsfmag__gt=0,
            )
        )


@citation(
    doi=["10.1088/1538-3873/aae3d9", "10.1093/mnras/staa2587"],
    ads_bibcode=["2018PASP..130l8001T", "2021MNRAS.500.1633B"],
)
class Ps1Star(Ps1):
    """
    Pan-STARRS 1 Source Types and Redshifts with Machine Learning (PS1-STRM)
    catalogue, which classifies sources as point sources, quasars, or galaxies,
    selecting for objects with Tachibana & Miller 18 point source score >
    0.83, Beck+21 prob_galaxy < 0.7, Beck+21 prob_star > 0.7, and Beck+21
    prob_qso < 0.7
    """

    name = "PS1 STRM"

    def query(self, ra, dec, radius=RADIUS_ARCSEC):
        query_set = super().query(ra, dec, radius)
        return query_set.filter(
            ps_score__gt=PS1_TB18_POINT_SOURCE_THRESHOLD,
            prob_galaxy__lt=PS1_B21_DECISION_BOUNDARY,
            prob_star__gt=PS1_B21_DECISION_BOUNDARY,
            prob_qso__lt=PS1_B21_DECISION_BOUNDARY,
        )


@citation(
    doi=["10.1088/1538-3873/aae3d9", "10.1093/mnras/staa2587"],
    ads_bibcode=["2018PASP..130l8001T", "2021MNRAS.500.1633B"],
)
class Ps1Qso(Ps1):
    """
    Pan-STARRS 1 Source Types and Redshifts with Machine Learning (PS1-STRM)
    catalogue, which classifies sources as point sources, quasars, or galaxies,
    selecting for objects with Beck+21 prob_galaxy < 0.7, Beck+21 prob_star <
    0.7, and Beck+21 prob_qso > 0.7
    """

    name = "PS1 STRM"

    def query(self, ra, dec, radius=RADIUS_ARCSEC):
        query_set = super().query(ra, dec, radius)
        return query_set.filter(
            prob_galaxy__lt=PS1_B21_DECISION_BOUNDARY,
            prob_star__lt=PS1_B21_DECISION_BOUNDARY,
            prob_qso__gt=PS1_B21_DECISION_BOUNDARY,
        )


@citation(
    doi="10.1007/s10509-015-2254-2",
    ads_bibcode="2015Ap&SS.357...75M",
    version="5th edition",
    data_url="https://heasarc.gsfc.nasa.gov/w3browse/all/romabzcat.html",
)
class RomaBzcat(StaticCatalog):
    """
    Roma-BZCAT catalog of over 3000 blazars.
    """

    name = "Roma-BZCAT"
    catalog_model = RomaBzcatQ3C
    colmap = {
        "rid":"trove_uniq",
        "name": "name",
        "ra": "ra",
        "dec": "dec",
        "z": "z",
        "z_err": "z_err",
        "rmag": "default_mag",
        }
    mag_colname = "rmag"

    def to_standardized_catalog(self, df):
        df = self._standardize_df(df)
        df["z_neg_err"] = df.z_err
        df["z_pos_err"] = df.z_err
        df["lumdist"] = cosmo.luminosity_distance(df.z).to(u.Mpc).value
        df["lumdist_err"] = cosmo.luminosity_distance(df.z_err).to(u.Mpc).value
        df["lumdist_neg_err"] = df.lumdist_err
        df["lumdist_pos_err"] = df.lumdist_err
        df["z_type"] = "spec-z"
        df["submitter"] = ""
        return df


@citation(
    doi="10.1088/0067-0049/219/1/12",
    ads_bibcode="2015ApJS..219...12A",
    version="DR11 & DR12",
)
class Sdss12Photoz(StaticCatalog):
    """
    Photometric redshifts catalog built using imaging and spectra from Data
    Releases 11 and 12 of SDSS
    """

    name = "SDSS DR12"
    mag_colname = "rmag"
    catalog_model = Sdss12PhotozQ3C
    colmap = {
        "sid": "trove_uniq",
        "name": "name",
        "ra": "ra",
        "dec": "dec",
        "zph": "z",
        "e_zph": "z_err",
        "rmag": "default_mag",
    }
    hierarchical_name_columns = ["sdss12", "sdssid"]
    
    def to_standardized_catalog(self, df):
        df["filter"] = "r"
        df = self._standardize_df(df)
        df["z_neg_err"] = df.z_err
        df["z_pos_err"] = df.z_err
        df["lumdist"] = cosmo.luminosity_distance(df.z).to(u.Mpc).value
        df["lumdist_err"] = cosmo.luminosity_distance(df.z_err).to(u.Mpc).value
        df["lumdist_neg_err"] = df.lumdist_err
        df["lumdist_pos_err"] = df.lumdist_err
        df["z_type"] = "photo-z"
        df["submitter"] = ""
        return df


@citation(
    doi="10.1088/0067-0049/219/1/12",
    ads_bibcode="2015ApJS..219...12A",
    version="DR11 & DR12",
)
class Sdss12PhotozGalaxy(Sdss12Photoz):
    """
    Photometric redshifts catalog built using imaging and spectra from Data
    Releases 11 and 12 of SDSS, filtering to select for **galaxies**
    """

    name = "SDSS DR12"

    def query(self, ra, dec, radius=RADIUS_ARCSEC):
        query_set = super().query(ra, dec, radius)
        return query_set.filter(
            Q(
                classifier=3, # galaxy
                spclass="GALAXY",
            ) |
            Q(
                spclass="QSO"
            ),
            f_zsp=0, # zwarning flag
        )


@citation(
    doi="10.1088/0067-0049/219/1/12",
    ads_bibcode="2015ApJS..219...12A",
    version="DR11 & DR12",
)
class Sdss12PhotozQuasar(Sdss12Photoz):
    """
    Photometric redshifts catalog built using imaging and spectra from Data
    Releases 11 and 12 of SDSS, filtering to select for **quasars**
    """

    name = "SDSS DR12"

    def query(self, ra, dec, radius=RADIUS_ARCSEC):
        query_set = super().query(ra, dec, radius)
        return query_set.filter(
            spclass="QSO"
        )


@citation(
    doi="10.1088/0067-0049/219/1/12",
    ads_bibcode="2015ApJS..219...12A",
    version="DR11 & DR12",
)
class Sdss12PhotozStar(Sdss12Photoz):
    """
    Photometric redshifts catalog built using imaging and spectra from Data
    Releases 11 and 12 of SDSS, filtering to select for **stars**
    """

    name = "SDSS DR12"

    def query(self, ra, dec, radius=RADIUS_ARCSEC):
        query_set = super().query(ra, dec, radius)
        return query_set.filter(
            classifier=6, # star
            spclass="STAR"
        )


@citation()
class TwoMass(StaticCatalog):
    """
    TODO: Add short description
    TODO: Add citation
    """

    name = "2MASS"
    catalog_model = TwomassQ3C
    ra_colname = "ra"
    dec_colname = "decl"


@citation(doi="10.3847/1538-4365/ab9cae", ads_bibcode="2020ApJS..249...18C")
class ZtfVarStar(StaticCatalog):
    """
    Periodic variable stars from the Zwicky Transient Facility
    """

    name = "ZTF"
    catalog_model = ZtfVarstarQ3C
    ra_colname = "radeg"
    dec_colname = "dedeg"
