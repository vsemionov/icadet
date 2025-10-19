# Copyright 2025 Victor Semionov
# Licensed under the Creative Commons Attribution-NonCommercial 4.0 International License.
# To view a copy of this license, visit https://creativecommons.org/licenses/by-nc/4.0/

import sys
from pathlib import Path

import numpy as np
import pandas as pd

import pydicom as dcm


class SeriesLoader:
    def __init__(
            self,
            orientation_eps_deg: float = 1,
            max_misoriented: int = 1,
            rescale_values: bool = True,
            debug: bool = False,
    ):
        self.orientation_eps_deg = orientation_eps_deg
        self.max_misoriented = max_misoriented
        self.rescale_values = rescale_values
        self.debug = debug

    def load_volume(self, series_path: Path):
        ds, meta = self._load_volume_metadata(series_path)

        normals = np.stack(meta['normal'])
        ref_idx, normal, matches = self._find_central_slice(normals, normalize=True)
        ref_row = meta.iloc[ref_idx]

        filtered = meta[matches]
        if len(meta) - len(filtered) > self.max_misoriented:
            print(f'Warning: {len(meta) - len(filtered)} misoriented slices', file=sys.stderr)
            if self.debug:
                for n in normals[~matches]:
                    deg = np.arccos(n @ normal) * 180 / np.pi
                    print(f' - {deg:.3f} deg', file=sys.stderr)
        meta = filtered

        if meta['rescale_type'].nunique(dropna=False) > 1:
            meta.loc[:, 'rescale_type'] = None
            print('Warning: multiple rescale types ignored', file=sys.stderr)

        # order slices along the axis of orientation
        axis = np.argmax(np.abs(normal))
        ascending = normal[axis] > 0
        meta = meta.sort_values('position', key=lambda pos: pos.map(lambda p: p[axis]), ascending=ascending)

        dicom_to_patient = self._get_dicom_to_patient(meta, ref_row, normal)
        volume, dicom_to_volume = self._load_oriented(ds, meta, ref_row, normal, axis)
        volume = np.expand_dims(volume, 0)  # channel dimension

        rescale_type = ref_row['rescale_type']
        if rescale_type != 'HU':
            rescale_type = None

        metadata = {
            'dicom_to_patient': dicom_to_patient,
            'dicom_to_volume': dicom_to_volume,
            'rescale_type': rescale_type,
        }

        return volume, metadata

    def patient_position(self, slice_path: Path, frame: int | None, image_pos: tuple[float, float]):
        position, orientation, spacing = self._load_slice_metadata(slice_path, frame)

        row, col = self._split_orientation(orientation, normalize=True)
        image_x, image_y = image_pos
        dx, dy = spacing

        patient_pos = position + row * (image_x * dx) + col * (image_y * dy)
        return patient_pos

    def _load_volume_metadata(self, series_path: Path):
        slice_paths = list(series_path.glob('*.dcm'))

        meta = pd.DataFrame([{
            'ds': (ds := dcm.dcmread(path)),
            'num_frames': (num_frames := self._get_num_frames(ds)),
            **({
                'position': ds.ImagePositionPatient,
                'orientation': (orientation := ds.ImageOrientationPatient),
                'normal': self._get_normal(orientation),
                'spacing': ds.PixelSpacing,
                'rescale_type': (
                    (ds.get('RescaleType') or 'HU').strip().upper()
                    if self.rescale_values and ds.Modality.strip().upper() == 'CT'
                    else None
                ),
                'rescale_slope': ds.get('RescaleSlope') or 1 if self.rescale_values else None,
                'rescale_intercept': ds.get('RescaleIntercept') or 0 if self.rescale_values else None,
            } if num_frames == 1 else {}),
        } for path in slice_paths])
        ds = None

        multiframe_idx = meta.index[meta['num_frames'] > 1]
        num_multiframe = len(multiframe_idx)
        assert num_multiframe < 2

        if num_multiframe:
            ds, num_frames = meta.loc[multiframe_idx[0], ['ds', 'num_frames']]

            elements = list(ds.iterall())
            positions = [el.value for el in elements if el.keyword == 'ImagePositionPatient']
            orientations = [el.value for el in elements if el.keyword == 'ImageOrientationPatient']
            spacings = [el.value for el in elements if el.keyword == 'PixelSpacing']
            assert len(positions) == num_frames
            assert len(orientations) in [1, num_frames]
            assert len(spacings) in [1, num_frames]
            normals = [self._get_normal(ori) for ori in orientations]

            modality = ds.Modality.strip().upper()
            rescale_types = rescale_slopes = rescale_intercepts = [None]
            if self.rescale_values:
                if modality == 'CT':
                    rescale_types = [
                        (el.value or 'HU').strip().upper()
                        for el in elements
                        if el.keyword == 'RescaleType'
                    ] or ['HU']
                rescale_slopes = [el.value or 1 for el in elements if el.keyword == 'RescaleSlope'] or [1]
                rescale_intercepts = [el.value or 0 for el in elements if el.keyword == 'RescaleIntercept'] or [0]
            assert len(rescale_types) in [1, num_frames]
            assert len(rescale_slopes) in [1, num_frames]
            assert len(rescale_intercepts) in [1, num_frames]

            meta = pd.DataFrame({
                'frame': range(num_frames),
                'position': positions,
                'orientation': orientations * (num_frames // len(orientations)),
                'normal': normals * (num_frames // len(normals)),
                'spacing':  spacings * (num_frames // len(spacings)),
                'rescale_type': rescale_types * (num_frames // len(rescale_types)),
                'rescale_slope': rescale_slopes * (num_frames // len(rescale_slopes)),
                'rescale_intercept': rescale_intercepts * (num_frames // len(rescale_intercepts)),
            })

        return ds, meta

    def _load_slice_metadata(self, slice_path: Path, frame: int | None):
        ds = dcm.dcmread(slice_path)

        if frame is None:
            # single-frame dicom
            position = ds.ImagePositionPatient
            orientation = ds.ImageOrientationPatient
            spacing = np.array(ds.PixelSpacing)

        else:
            # multi-frame dicom
            elements = list(ds.iterall())
            positions = [el.value for el in elements if el.keyword == 'ImagePositionPatient']
            orientations = [el.value for el in elements if el.keyword == 'ImageOrientationPatient']
            spacings = [el.value for el in elements if el.keyword == 'PixelSpacing']
            # already sanity checked when loading the volume

            position = positions[frame]
            orientation = orientations[frame] if len(orientations) > 1 else orientations[0]
            spacing = spacings[frame] if len(spacings) > 1 else spacings[0]

        return position, orientation, spacing

    def _get_num_frames(self, ds: dcm.Dataset):
        # NumberOfFrames is not available in the test set
        if hasattr(ds, 'NumberOfFrames'):
            return ds.NumberOfFrames or 1  # some dicoms have this as None

        data = ds.pixel_array

        if data.ndim < 3 or data.ndim == 3 and data.shape[-1] in [1, 3]:
            return 1

        num_frames = data.shape[0]
        return num_frames

    def _get_normal(self, orientation: list[float], normalize: bool = False):
        row, col = self._split_orientation(orientation)
        n = np.cross(row, col)
        if normalize:
            n = n / np.linalg.norm(n)
        return n

    def _split_orientation(self, orientation: list[float], normalize: bool = False):
        row, col = np.array(orientation[:3]), np.array(orientation[3:])
        if normalize:
            row, col = [v / np.linalg.norm(v) for v in [row, col]]
        return row, col

    def _find_central_slice(self, normals: np.ndarray, normalize: bool = False):
        # find the slice with the most similarly oriented slices
        if normalize:
            normals = normals / np.linalg.norm(normals, axis=1, keepdims=True)

        similarities = normals @ normals.T
        similar = similarities >= np.cos(self.orientation_eps_deg * np.pi / 180)
        similarities[~similar] = 0
        ref_idx = similarities.sum(axis=1).argmax()

        normal, matches = normals[ref_idx], similar[ref_idx]
        return ref_idx, normal, matches

    def _load_oriented(
            self,
            ds: dcm.Dataset | None,
            meta: pd.DataFrame,
            ref_row: pd.Series,
            normal: np.ndarray,
            axis: int,
    ):
        def reflect_flip(transform, axis, size):
            transform[axis] *= -1
            transform[axis, 3] += size - 1

        row, col = self._split_orientation(ref_row['orientation'], normalize=True)
        transform = np.eye(4)

        volume = ds.pixel_array if ds is not None else None
        if volume is None:
            images = meta['ds'].map(self._load_slice)
            volume = np.stack(images)
        else:
            volume = self._load_subvolume(volume, meta['frame'])
        self._rescale_values(volume, meta)

        if axis != 2:
            # incorrect axis, transform the volume
            if np.abs(row[2]) > np.abs(col[2]):
                volume = volume.transpose(2, 1, 0)
                transform[[0, 2]] = transform[[2, 0]]
                normal, row = row, normal

            else:
                volume = volume.transpose(1, 0, 2)
                transform[[1, 2]] = transform[[2, 1]]
                normal, col = col, normal

        if np.abs(row[1]) > np.abs(col[1]):
            volume = volume.transpose(0, 2, 1)
            transform[[0, 1]] = transform[[1, 0]]
            row, col = col, row

        if normal[2] < 0:
            volume = volume[::-1]
            reflect_flip(transform, 2, volume.shape[0])
            normal = -normal

        if col[1] < 0:
            volume = volume[:, ::-1]
            reflect_flip(transform, 1, volume.shape[1])
            col = -col

        if row[0] < 0:
            volume = volume[:, :, ::-1]
            reflect_flip(transform, 0, volume.shape[2])
            row = -row

        return volume, transform

    def _get_dicom_to_patient(
            self,
            meta: pd.DataFrame,
            ref_row: pd.Series,
            normal: np.ndarray,
    ):
        row, col = self._split_orientation(ref_row['orientation'], normalize=True)
        spacing = ref_row['spacing']
        dx, dy = spacing

        startpos, endpos = [np.array(v) for v in meta['position'].iloc[[0, -1]]]
        delta_proj = (endpos - startpos) @ normal * normal
        dz = np.linalg.norm(delta_proj) / (len(meta) - 1 or 1)

        transform = np.eye(4)
        transform[:3, 0] = row * dx
        transform[:3, 1] = col * dy
        transform[:3, 2] = normal * dz
        transform[:3, 3] = startpos

        return transform

    def _load_slice(self, ds: dcm.Dataset):
        image = ds.pixel_array
        assert image.ndim == 2
        image = image.astype(np.float32)
        return image

    def _load_subvolume(self, volume: np.ndarray, frames: pd.Series):
        assert volume.ndim == 3
        depth = volume.shape[0]
        if len(frames) != depth or (frames != np.arange(depth)).any():
            volume = volume[frames]
        volume = volume.astype(np.float32)
        return volume

    def _rescale_values(self, volume: np.ndarray, meta: pd.DataFrame):
        assert volume.shape[0] == len(meta)
        if self.rescale_values:
            for i, (rescale_slope, rescale_intercept) in \
                    enumerate(zip(meta['rescale_slope'], meta['rescale_intercept'])):
                if rescale_slope != 1:
                    volume[i] *= rescale_slope
                if rescale_intercept != 0:
                    volume[i] += rescale_intercept
