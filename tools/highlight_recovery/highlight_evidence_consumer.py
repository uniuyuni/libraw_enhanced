"""Explicit prototype adapter from CFA evidence to the existing colour/Y estimators."""
from dataclasses import dataclass
import numpy as np
from highlight_evidence import ObservationEvidence, EstimateEvidence, luminance_adapter
from highlight_luminance_colour import estimate_colour
from highlight_raw_luminance import reconstruct_luminance

VERSION = '0.1.0'


@dataclass
class ColourYResult:
    observation: ObservationEvidence
    colour: EstimateEvidence
    ratio_y: EstimateEvidence
    q: np.ndarray
    luminance: np.ndarray
    provenance: dict


def estimate_from_observation(observation,
                              y_coeff,
                              *,
                              slot_to_rgb=None,
                              response_gain=None,
                              response_state=None,
                              response_source=None,
                              response_domain=None,
                              model_domain=None,
                              uncalibrated_var_as_relative=False):
    """Fit existing 3-colour model; 4-slot conversion requires explicit provenance.

    Four-slot measurements are divided by the declared positive response gain;
    values are mapped per site, never averaged. Colour and Y use the same declared
    observation variance; q uncertainty and correlations are not propagated.
    """
    if observation.slot_count == 3:
        if any(v is not None
               for v in (slot_to_rgb, response_gain, response_state,
                         response_source, response_domain, model_domain)):
            raise ValueError(
                'three-slot default uses existing input domain without conversion'
            )
        model = observation
        provenance = {
            'conversion': 'none',
            'colour_fit':
            'observation variance when supplied; otherwise unit proxy',
            'variance_state': observation.variance_state
        }
    else:
        if slot_to_rgb is None or tuple(slot_to_rgb) != (0, 1, 2, 1):
            raise ValueError(
                'four-slot input requires explicit mapping (0,1,2,1)')
        gains = np.asarray(response_gain, dtype=np.float64)
        if gains.shape != (4, ) or not np.isfinite(gains).all() or np.any(
                gains <= 0):
            raise ValueError('four positive finite response gains required')
        if response_state not in (
                'relative',
                'empirical', 'sensor_calibrated') or not isinstance(
                    response_source,
                    str) or not response_source.strip() or not isinstance(
                        response_domain,
                        str) or not response_domain.strip() or not isinstance(
                            model_domain, str) or not model_domain.strip():
            raise ValueError(
                'response state, source and shared model domain are required')
        channel = np.asarray(slot_to_rgb, dtype=np.uint8)[observation.cfa]
        gain = gains[observation.cfa]
        variance = None if observation.variance is None else observation.variance / (
            gain * gain)
        model = ObservationEvidence(observation.mosaic / gain,
                                    channel,
                                    observation.valid,
                                    observation.clipped,
                                    observation.relative_weight,
                                    variance,
                                    observation.variance_state,
                                    observation.recovery_extent,
                                    observation.near_clip_state,
                                    slot_count=3)
        provenance = {
            'conversion':
            'per-site response normalization; no green averaging',
            'slot_to_rgb':
            list(slot_to_rgb),
            'response_gain':
            gains.tolist(),
            'response_state':
            response_state,
            'response_source':
            response_source,
            'response_domain':
            response_domain,
            'model_domain':
            model_domain,
            'variance_state':
            observation.variance_state,
            'colour_fit':
            'observation variance when supplied; otherwise unit proxy'
        }
    valid, variance = luminance_adapter(
        model, uncalibrated_var_as_relative=uncalibrated_var_as_relative)
    q, anchors, distance, _, info = estimate_colour(model.mosaic,
                                                    model.cfa,
                                                    valid,
                                                    y_coeff,
                                                    noise_variance=variance)
    if info['available']:
        luminance, support, diag = reconstruct_luminance(
            model.mosaic,
            model.cfa,
            valid,
            q,
            y_coeff,
            noise_variance=variance)
        factor = diag['intercept_variance_factor']
    else:
        luminance = np.full(model.mosaic.shape, np.nan)
        support = np.zeros(model.mosaic.shape, bool)
        factor = np.full(model.mosaic.shape, np.nan)
    colour = EstimateEvidence(np.isfinite(q).all(axis=-1),
                              anchors=anchors,
                              anchor_distance=distance)
    calibrated = variance is not None and model.variance_state == 'sensor_calibrated'
    ratio = EstimateEvidence(
        support,
        conditional_variance=factor if calibrated else None,
        variance_factor=factor,
        calibration_state='sensor_calibrated' if calibrated else 'unknown')
    policy = ('unit_proxy'
              if variance is None else 'sensor_calibrated_inverse_variance'
              if model.variance_state == 'sensor_calibrated' else
              'uncalibrated_relative_variance_explicit_opt_in')
    provenance['noise_weight_policy'] = policy
    provenance[
        'colour_fit'] = 'unit proxy' if variance is None else 'inverse supplied variance; conditional weights'
    provenance['variance_factor_units'] = (
        'unit-noise amplification factor' if variance is None else
        'conditional model-Y squared units' if calibrated else
        'relative proxy scale; absolute model-Y variance is not calibrated')
    provenance[
        'y_factor'] = 'fixed-q and fixed-response conditional factor; q/response uncertainty and correlations not propagated'
    return ColourYResult(observation, colour, ratio, q, luminance, provenance)
