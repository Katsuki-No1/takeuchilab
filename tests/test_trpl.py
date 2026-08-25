import io
import os
import typing as t

import numpy as np
import numpy.typing as npt
import pandas as pd
import pytest
import pytest_mock

from tests import FixtureRequest
from tlab_analysis import trpl

WAVELENGTH_RESOLUTION = 640
TIME_RESOLUTION = 480


@pytest.fixture(params=[0, 1, 2])
def data(request: FixtureRequest[int]) -> trpl.TRPLData:
    random = np.random.RandomState(request.param)
    header = bytes.fromhex(
        "49 4d cd 01 80 02 e0 01 00 00 00 00 02 00 00 00"
        "00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00"
        "00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00"
        "00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00"
    )
    metadata = [
        "HiPic,1.0,100,1.0,0,0,4,8,0,0,0,01-01-1970,00:00:00,"
        "0,0,0,0,0, , , , ,0,0,0,0,0, , ,0,, , , ,0,0,, ,0,0,0,0,0,0,0,0,0,0,2,"
        "1,nm,*0614925,2,1,ns,*0619021,0,0,0,0,0,0,0,0,0,2,0,0,0,0,0.0,0,0,"
        "StopCondition:PhotonCounting, Frame=10000, Time=300.0[sec], CountingRate=0.10[%]\n",  # noqa: E501
        "Streak:Time=10 ns, Mode=Operate, Shutter=0, MCPGain=10, MCPSwitch=1,\n",
        "Spectrograph:Wavelength=490.000[nm], Grating=2 : 150g/mm, SlitWidthIn=100[um], Mode=Spectrograph\n",  # noqa: E501
        "Date:1970/01/01,00:00:00\n",
    ]
    time = np.linspace(
        0,
        [2, 5, 10][request.param],
        TIME_RESOLUTION,
        dtype=np.float32,
    )
    wavelength = np.linspace(
        *([(200, 400), (300, 600), (200, 600)][request.param]),
        WAVELENGTH_RESOLUTION,
        dtype=np.float32,
    )
    df = pd.DataFrame(
        dict(
            time=np.repeat(time, len(wavelength)),
            wavelength=np.tile(wavelength, len(time)),
            intensity=random.randint(
                0, 100, WAVELENGTH_RESOLUTION * TIME_RESOLUTION, dtype=np.uint16
            ),
        )
    )
    data = trpl.TRPLData(df, header, metadata)
    return data


@pytest.fixture()
def raw_binary(data: trpl.TRPLData) -> bytes:
    u8167 = trpl.TRPLData.u8167
    return (
        data.header
        + "".join(data.metadata).encode(u8167.encoding)
        + data.intensity.to_numpy(dtype=np.uint16)
        .tobytes("C")
        .ljust(u8167.sector_size * u8167.num_sector_intensity, b"\x00")
        + data.wavelength.unique()
        .astype(np.float32)
        .tobytes("C")
        .ljust(u8167.sector_size * u8167.num_sector_wavelength, b"\x00")
        + data.time.unique()
        .astype(np.float32)
        .tobytes("C")
        .ljust(u8167.sector_size * u8167.num_sector_time, b"\x00")
    )


@pytest.mark.parametrize("filename", ["trpl_testcase.img"])
@pytest.mark.usefixtures("write_raw_binary")
def test_read_file_from_str_or_pathlike(
    filepath: str | os.PathLike[str], data: trpl.TRPLData
) -> None:
    actual = trpl.read_file(filepath)
    assert actual == data


def test_read_file_from_buffer(raw_binary: bytes, data: trpl.TRPLData) -> None:
    with io.BytesIO(raw_binary) as f:
        actual = trpl.read_file(f)
    assert actual == data


def test_read_file_invalid_type() -> None:
    with pytest.raises(ValueError):
        trpl.read_file(None)  # type: ignore


def describe_trpl_data() -> None:
    def test_time(data: trpl.TRPLData) -> None:
        pd.testing.assert_series_equal(data.time, data.df["time"].astype(float))

    def test_wavelength(data: trpl.TRPLData) -> None:
        pd.testing.assert_series_equal(
            data.wavelength, data.df["wavelength"].astype(float)
        )

    def test_instensity(data: trpl.TRPLData) -> None:
        pd.testing.assert_series_equal(
            data.intensity, data.df["intensity"].astype(float)
        )

    def test_to_streak_image(data: trpl.TRPLData) -> None:
        img = data.to_streak_image()
        assert img.shape == (TIME_RESOLUTION, WAVELENGTH_RESOLUTION)
        assert np.all(
            img
            == data.intensity.to_numpy(np.float32).reshape(
                TIME_RESOLUTION, WAVELENGTH_RESOLUTION
            ),
        )

    def test_to_raw_binary(data: trpl.TRPLData, raw_binary: bytes) -> None:
        assert data.to_raw_binary() == raw_binary

    @pytest.mark.parametrize("time_range", [None, (0.0, 1.0)])
    def test_aggregate_along_time(
        data: trpl.TRPLData, time_range: tuple[float, float] | None
    ) -> None:
        actual = data.aggregate_along_time(time_range)
        if time_range is None:
            time_range = data.time.min(), data.time.max()
        expected = (
            data.df[data.time.between(*time_range)]
            .groupby("wavelength")
            .sum()
            .drop("time", axis=1)
            .sort_values("wavelength")
            .reset_index()
        )
        assert actual.attrs["time_range"] == time_range
        pd.testing.assert_frame_equal(actual, expected)

    @pytest.mark.parametrize("wavelength_range", [None, (0.0, 1.0)])
    @pytest.mark.parametrize("time_offset", ["auto", 1.0])
    @pytest.mark.parametrize("intensity_offset", ["auto", 1.0])
    def test_aggregate_along_wavelength_with_wavelength_range(
        data: trpl.TRPLData,
        wavelength_range: tuple[float, float] | None,
        time_offset: t.Literal["auto"] | float,
        intensity_offset: t.Literal["auto"] | float,
        mocker: pytest_mock.MockerFixture,
    ) -> None:
        find_scdc_mock = mocker.patch(
            "tlab_analysis.utils.find_scdc", return_value=(0.0, 0.0)
        )
        actual = data.aggregate_along_wavelength(
            wavelength_range, time_offset, intensity_offset
        )
        if wavelength_range is None:
            wavelength_range = data.wavelength.min(), data.wavelength.max()
        if time_offset == "auto":
            time_offset = float(find_scdc_mock.return_value[0])
        if intensity_offset == "auto":
            intensity_offset = float(find_scdc_mock.return_value[1])
        expected = (
            data.df[data.wavelength.between(*wavelength_range)]
            .groupby("time")
            .sum()
            .drop("wavelength", axis=1)
            .sort_values("time")
            .reset_index()
        )
        expected["time"] -= time_offset
        expected["intensity"] -= intensity_offset
        assert actual.attrs["wavelength_range"] == wavelength_range
        assert actual.attrs["time_offset"] == time_offset
        assert actual.attrs["intensity_offset"] == intensity_offset
        pd.testing.assert_frame_equal(actual, expected)


def _trpl_data_from_image(
    time: npt.NDArray[np.float64],
    wavelength: npt.NDArray[np.float64],
    image: npt.NDArray[np.float64],
) -> trpl.TRPLData:
    return trpl.TRPLData(
        pd.DataFrame(
            {
                "time": np.repeat(time, len(wavelength)),
                "wavelength": np.tile(wavelength, len(time)),
                "intensity": image.reshape(-1),
            }
        )
    )


def test_calculate_integrated_emission_uses_per_wavelength_background() -> None:
    time = np.array([0.0, 0.2, 0.5, 0.6, 0.7, 0.8])
    wavelength = np.array([500.0, 510.0, 520.0, 530.0])
    baseline = np.array([10.0, 20.0, 30.0, 40.0])
    corrected = np.zeros((len(time), len(wavelength)))
    corrected[0] = -1.0
    corrected[1] = 1.0
    corrected[2, :3] = [4.0, 5.0, 6.0]
    corrected[3:, 3] = [7.0, 8.0, 9.0]
    data = _trpl_data_from_image(time, wavelength, baseline + corrected)

    actual = data.calculate_integrated_emission(
        background_time_range=(0.0, 0.2),
        threshold_sigma=3.0,
        min_consecutive_pixels=3,
    )

    expected_mask = np.zeros_like(corrected, dtype=bool)
    expected_mask[2, :3] = True
    expected_mask[3:, 3] = True
    assert actual.integrated_emission_intensity == pytest.approx(39.0)
    assert actual.peak_time == 0.5
    assert actual.peak_index == 2
    assert actual.background_time_pixel_count == 2
    assert actual.background_pixel_count == 8
    assert actual.candidate_pixel_count == 6
    assert actual.signal_pixel_count == 6
    np.testing.assert_allclose(actual.background_mean, baseline)
    np.testing.assert_allclose(actual.background_noise_std, 1.0)
    np.testing.assert_array_equal(actual.signal_mask, expected_mask)
    np.testing.assert_allclose(
        actual.wavelength_integrated_time,
        [0.5, 0.6, 0.7, 0.8],
    )
    np.testing.assert_allclose(
        actual.wavelength_integrated_intensity,
        [15.0, 7.0, 8.0, 9.0],
    )
    assert actual.integrated_emission_intensity == pytest.approx(
        actual.wavelength_integrated_intensity.sum()
    )
    pd.testing.assert_frame_equal(
        actual.to_wavelength_integrated_dataframe(),
        pd.DataFrame(
            {
                "time": [0.5, 0.6, 0.7, 0.8],
                "wavelength_integrated_intensity": [15.0, 7.0, 8.0, 9.0],
            }
        ),
    )
    np.testing.assert_allclose(
        actual.time_integrated_wavelength,
        wavelength,
    )
    np.testing.assert_allclose(
        actual.time_integrated_intensity,
        [4.0, 5.0, 6.0, 24.0],
    )
    pd.testing.assert_frame_equal(
        actual.to_time_integrated_dataframe(),
        pd.DataFrame(
            {
                "wavelength": wavelength,
                "time_integrated_intensity": [4.0, 5.0, 6.0, 24.0],
            }
        ),
    )


def test_calculate_integrated_emission_rejects_pre_peak_and_short_runs() -> None:
    time = np.array([0.0, 0.2, 0.4, 0.5, 0.6, 0.7, 0.8])
    wavelength = np.arange(6, dtype=float) + 500.0
    baseline = np.full(len(wavelength), 10.0)
    corrected = np.zeros((len(time), len(wavelength)))
    corrected[0] = -1.0
    corrected[1] = 1.0
    corrected[2, :3] = 10.0  # Valid run, but before the detected peak.
    corrected[3, :3] = 20.0  # Peak and accepted wavelength run.
    corrected[4, 5] = 10.0  # Isolated spike.
    corrected[5, 3:5] = 10.0  # Two-pixel run.
    corrected[6, 2] = 3.0  # Equal to, rather than greater than, 3 sigma.
    data = _trpl_data_from_image(time, wavelength, baseline + corrected)

    actual = data.calculate_integrated_emission(
        background_time_range=(0.0, 0.2)
    )

    expected_mask = np.zeros_like(corrected, dtype=bool)
    expected_mask[3, :3] = True
    assert actual.peak_time == 0.5
    assert actual.candidate_pixel_count == 6
    assert actual.signal_pixel_count == 3
    assert actual.integrated_emission_intensity == pytest.approx(93.0)
    np.testing.assert_array_equal(actual.signal_mask, expected_mask)
    np.testing.assert_allclose(
        actual.wavelength_integrated_time,
        [0.5, 0.6, 0.7, 0.8],
    )
    np.testing.assert_allclose(
        actual.wavelength_integrated_intensity,
        [60.0, 10.0, 20.0, 3.0],
    )
    np.testing.assert_allclose(
        actual.time_integrated_wavelength,
        wavelength,
    )
    np.testing.assert_allclose(
        actual.time_integrated_intensity,
        [20.0, 20.0, 20.0, 0.0, 0.0, 0.0],
    )


def test_calculate_integrated_emission_uses_post_peak_tail_background_and_clips_negative_excess(
) -> None:
    time = np.array([0.0, 0.1, 0.2, 0.3, 0.4, 0.5])
    wavelength = np.array([500.0, 510.0, 520.0])
    baseline = np.array([10.0, 20.0, 30.0])
    corrected = np.zeros((len(time), len(wavelength)))
    corrected[2] = 10.0
    corrected[3] = -5.0
    corrected[4] = -1.0
    corrected[5] = 1.0
    data = _trpl_data_from_image(time, wavelength, baseline + corrected)

    actual = data.calculate_integrated_emission(
        background_time_range=(0.4, 0.5),
        threshold_sigma=3.0,
        min_consecutive_pixels=3,
    )

    expected_mask = np.zeros_like(corrected, dtype=bool)
    expected_mask[2] = True
    assert actual.peak_time == 0.2
    np.testing.assert_allclose(actual.background_mean, baseline)
    np.testing.assert_allclose(actual.background_noise_std, 1.0)
    np.testing.assert_array_equal(actual.signal_mask, expected_mask)
    np.testing.assert_allclose(
        actual.wavelength_integrated_intensity,
        [30.0, 0.0, 0.0, 3.0],
    )
    np.testing.assert_allclose(
        actual.time_integrated_intensity,
        [10.0, 10.0, 10.0],
    )
    assert actual.integrated_emission_intensity == pytest.approx(33.0)
    assert actual.integrated_emission_intensity == pytest.approx(
        actual.wavelength_integrated_intensity.sum()
    )


def test_calculate_integrated_emission_sums_wavelengths_before_pixel_thresholding(
) -> None:
    time = np.array([0.0, 0.1, 0.2, 0.3, 0.4])
    wavelength = np.array([500.0, 510.0, 520.0])
    baseline = np.array([10.0, 20.0, 30.0])
    corrected = np.zeros((len(time), len(wavelength)))
    corrected[2] = 2.0
    corrected[3] = -1.0
    corrected[4] = 1.0
    data = _trpl_data_from_image(time, wavelength, baseline + corrected)

    actual = data.calculate_integrated_emission(
        background_time_range=(0.3, 0.4),
        threshold_sigma=3.0,
        min_consecutive_pixels=3,
    )

    assert actual.signal_pixel_count == 0
    np.testing.assert_allclose(
        actual.wavelength_integrated_intensity,
        [6.0, 0.0, 3.0],
    )
    assert actual.integrated_emission_intensity == pytest.approx(9.0)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"background_time_range": (0.0, 0.0)}, "at least two time pixels"),
        ({"background_time_range": (0.0, 0.5)}, "must not contain"),
        ({"background_time_range": (0.3, 0.2)}, "ascending order"),
        ({"threshold_sigma": 0.0}, "positive number"),
        ({"min_consecutive_pixels": 0}, "positive integer"),
        ({"min_consecutive_pixels": True}, "positive integer"),
    ],
)
def test_calculate_integrated_emission_validates_parameters(
    kwargs: dict[str, object],
    message: str,
) -> None:
    time = np.array([0.0, 0.2, 0.5, 0.6, 0.7])
    wavelength = np.array([500.0, 510.0, 520.0])
    image = np.ones((len(time), len(wavelength)))
    image[2:] += np.array([[5.0], [4.0], [3.0]])
    data = _trpl_data_from_image(time, wavelength, image)

    with pytest.raises(ValueError, match=message):
        data.calculate_integrated_emission(**kwargs)  # type: ignore[arg-type]


def test_calculate_integrated_emission_requires_rectangular_data() -> None:
    data = trpl.TRPLData(
        pd.DataFrame(
            {
                "time": [0.0, 0.0, 0.2],
                "wavelength": [500.0, 510.0, 500.0],
                "intensity": [1.0, 1.0, 1.0],
            }
        )
    )

    with pytest.raises(ValueError, match="complete rectangular"):
        data.calculate_integrated_emission()
