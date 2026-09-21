"""Sequential, conditional multilayer extension of the shared TPRS estimator.

Residuals are used only for support inference. Apply the union of accepted
windows once to the ORIGINAL migrated envelope. No GT or detector input.
"""
from pathlib import Path
import importlib.util
import json
import numpy as np

from . import support as _parent
ReferenceLibrary = _parent.ReferenceLibrary
DEFAULT = json.loads(json.dumps(_parent.DEFAULT))
DEFAULT.update(depth_rule='sequential_conditional_layers', maximum_layers=4,
               minimum_layer_separation_m=.030,
               minimum_conditional_gain=.020, continuation_null_multiplier=1.25,
               shallow_depth_uncertainty_m=.010, shallow_lateral_uncertainty_m=.008,
               conditional_coverage_fraction=.5)


class MultilayerProtector(_parent.UnifiedProtector):
    def __init__(self, library, config=None):
        super().__init__(library, DEFAULT if config is None else config)
        self.continuation_threshold = None
        self.continuation_coverage_threshold = None
        if self.config['minimum_layer_separation_m'] <= 0:
            raise ValueError('Layer separation must be positive.')
        if self.config['maximum_layers'] < 1:
            raise ValueError('maximum_layers must be at least one.')

    def adapt(self, observations):
        self.threshold = self.continuation_threshold = None
        self.continuation_coverage_threshold = None
        return super().adapt(observations)

    def _design(self, x, estimates):
        if not estimates:
            return np.empty((len(x), len(self.fi), 0))
        pairs = []
        for e in estimates:
            a, b = self.atom(x, e['position_m'], e['depth_m'], e['family'])
            pairs.append(np.stack([a[:, self.fi], b[:, self.fi]], axis=-1))
        A = np.concatenate(pairs, axis=-1)
        A /= np.maximum(np.linalg.norm(A.reshape(-1, A.shape[-1]), axis=0), 1e-15)
        return A

    @staticmethod
    def _residual(A, y):
        if A.shape[1] == 0:
            return y.copy()
        return y - A @ np.linalg.lstsq(A, y, rcond=1e-9)[0]

    def _conditioning_support(self, accepted):
        """Local shallow-model flexibility; these atoms never create windows.

        One grid cell of depth/lateral uncertainty and both calibrated response
        families absorb first-layer mismatch before crediting a deeper object.
        """
        expanded = {}
        dz = self.config['shallow_depth_uncertainty_m']
        dx = self.config['shallow_lateral_uncertainty_m']
        d0, d1, _ = self.config['candidate_depths_m']
        for e in accepted:
            for px, pd in [(0.,0.),(-dx,0.),(dx,0.),(0.,-dz),(0.,dz)]:
                depth = e['depth_m']+pd
                if depth < d0-1e-9 or depth > d1+1e-9:
                    continue
                for family in self.library.families:
                    pos = e['position_m']+px
                    key = (round(pos,10),round(depth,10),family)
                    expanded[key] = dict(position_m=pos,depth_m=depth,family=family)
        return list(expanded.values())

    def conditional_fit(self, observation, accepted, depth_m):
        """Search one deeper plane after projecting out all accepted templates.

        Both observations and candidate columns are projected off the shallow
        model. This avoids rewarding a candidate merely for reproducing its tail.
        Same lateral position at a different accepted depth remains eligible.
        """
        cfg = self.config
        x, s = observation['x'], observation['signed']
        xn = np.arange(x[0], x[-1]+1e-12, cfg['spatial_step_m'])
        obs = np.stack([np.interp(xn, x, s[:, j]) for j in range(s.shape[1])], axis=1)
        obs -= obs.mean(axis=0, keepdims=True)
        y = obs[:, self.fi].ravel()
        power = float(np.sum(obs[:, self.ri]**2))
        if power == 0:
            return dict(depth_m=float(depth_m), score=0., estimates=[])
        conditioning = self._conditioning_support(accepted)
        A = self._design(xn, conditioning).reshape(len(y), 2*len(conditioning))
        M, _, meta = self.bank(xn)
        ids = [i for i, e in enumerate(meta) if abs(e['depth_m']-depth_m) < 1e-9]
        meta = [meta[i] for i in ids]
        B = M[ids].transpose(1, 0, 2).reshape(len(y), -1).copy()
        if A.shape[1]:
            u, singular, _ = np.linalg.svd(A, full_matrices=False)
            Q = u[:, singular > singular[0]*1e-9]
            y0 = y-Q@(Q.T@y)
            B -= Q@(Q.T@B)
        else:
            y0 = y.copy()
        blocks = B.reshape(len(y), -1, 2).transpose(1, 0, 2)
        u, singular, _ = np.linalg.svd(blocks, full_matrices=False)
        innovation = np.mean(singular**2, axis=1)
        # Reject columns numerically explained by the accepted model.
        u *= (singular > 1e-8)[:, None, :]
        flat = u.transpose(1, 0, 2).reshape(len(y), -1)
        residual = y0.copy()
        positions = np.array([e['position_m'] for e in meta])
        blocked = np.zeros(len(meta), bool)
        chosen, estimates = [], []
        for _ in range(cfg['maximum_atoms']):
            gains = np.sum((flat.T@residual).reshape(-1, 2)**2, axis=1)
            gains[blocked] = -1
            j = int(np.argmax(gains))
            if gains[j]/power < cfg['minimum_gain']:
                break
            chosen.append(j)
            C = np.column_stack([u[k] for k in chosen])
            residual = self._residual(C, y0)
            estimates.append(dict(**meta[j], gain_fraction=float(gains[j]/power),
                                  innovation_fraction=float(innovation[j])))
            blocked |= abs(positions-positions[j]) < cfg['lateral_exclusion_m']-1e-12
        explained = float(max(0., y0@y0-residual@residual))
        return dict(depth_m=float(depth_m), score=explained/power,
                    conditional_explained_fraction=explained/float(y0@y0) if y0@y0 else 0.,
                    residual_reference_fraction=float(y0@y0)/power, estimates=estimates)

    def prediction_gains(self, observation, accepted, added, return_details=False):
        """Nested coefficient prediction checks, conditional on selected support.

        Candidates and acquisition preprocessing use the full scan: these are
        internal consistency folds, NOT independent held-out scene validation.
        Negative improvements are preserved.
        """
        x, obs = observation['x'], observation['signed']
        conditioning = self._conditioning_support(accepted)
        A = self._design(x, conditioning+added)
        Y = obs[:, self.fi]
        n0 = 2*len(conditioning)
        gains, coverage = [], []
        for fold in range(self.config['folds']):
            test = np.arange(len(x)) % self.config['folds'] == fold
            train = ~test
            atr, ate = A[train].reshape(-1, A.shape[-1]), A[test].reshape(-1, A.shape[-1])
            ytr, yte = Y[train].ravel(), Y[test].ravel()
            ref = float(np.sum(obs[test][:, self.ri]**2))
            if ref == 0 or not np.any(train):
                gains.append(0.)
                coverage.append(0.)
                continue
            errors = []
            for count in (n0, A.shape[-1]):
                c = np.linalg.lstsq(atr[:, :count], ytr, rcond=1e-9)[0]
                errors.append(float(np.sum((yte-ate[:, :count]@c)**2)))
            gains.append((errors[0]-errors[1])/ref)
            coverage.append((errors[0]-errors[1])/errors[0] if errors[0] > 0 else 0.)
        return (gains, coverage) if return_details else gains

    def screen_layer(self, observation, accepted, added):
        # Leave-one-atom-out gains condition on ALL accepted and proposed atoms.
        conditioning = self._conditioning_support(accepted)
        bare = [{k: e[k] for k in ('position_m', 'depth_m', 'family', 'gain_fraction', 'innovation_fraction') if k in e}
                for e in conditioning+added]
        checked, _ = self.check_candidates(observation, dict(estimates=bare))
        rows = checked[len(conditioning):]
        if not rows:
            return [], []
        phase = np.radians([e['phase_degrees'] for e in rows])
        q = np.maximum([np.mean(e['predictive_gains']) for e in rows], 0.)
        theta = float(np.angle(np.sum(q*np.exp(1j*phase))))
        good = []
        for e, phi in zip(rows, phase):
            e['phase_projection'] = float(np.cos(phi-theta))
            e['phase_consistent'] = bool(e['predictive'] and e['phase_projection'] > 0)
            e['phase_reference_scope'] = 'within_candidate_layer'
            if e['phase_consistent']:
                good.append(e)
        return good, rows

    def calibrate(self):
        first = super().calibrate()
        null_rows, coverage_rows = [], []
        d0, d1, step = self.config['candidate_depths_m']
        depths = np.arange(d0, d1+step/2, step)
        for node, fit_row in zip(self.library.nodes, first['nodes']):
            obs = dict(signed=node.signed_response-node.signed_response.mean(axis=0, keepdims=True), x=node.lateral_m)
            xn = np.arange(node.lateral_m[0], node.lateral_m[-1]+1e-12, self.config['spatial_step_m'])
            canonical = np.stack([np.interp(xn,node.lateral_m,obs['signed'][:,j]) for j in range(len(self.t))],axis=1)
            canonical -= canonical.mean(axis=0,keepdims=True)
            explained = fit_row['score']*float(np.sum(canonical[:,self.ri]**2))
            local = float(np.sum(canonical[:,self.fi]**2))
            coverage_rows.append(dict(family=node.family,depth_m=node.nominal_depth_m,
                                      explained_fraction=explained/local if local else 0.))
            # Known geometry is from the independent calibration response only.
            support = [dict(position_m=node.center_m, depth_m=node.nominal_depth_m, family=node.family)]
            for depth in depths:
                if depth < node.nominal_depth_m+self.config['minimum_layer_separation_m']-1e-9:
                    continue
                r = self.conditional_fit(obs, support, float(depth))
                null_rows.append(dict(family=node.family, source_depth_m=node.nominal_depth_m,
                                      candidate_depth_m=float(depth), gain=r['score']))
        null_max = max((r['gain'] for r in null_rows), default=0.)
        self.continuation_threshold = max(self.config['minimum_conditional_gain'],
                                         self.config['continuation_null_multiplier']*null_max)
        self.continuation_coverage_threshold = self.config['conditional_coverage_fraction']*min(r['explained_fraction'] for r in coverage_rows)
        return dict(**first, continuation_threshold=self.continuation_threshold,
                    continuation_coverage_threshold=self.continuation_coverage_threshold,
                    coverage_calibration=coverage_rows,
                    coverage_formula='conditional_coverage_fraction * min independent single-target fit explained fraction',
                    continuation_formula='max(minimum_conditional_gain, null_multiplier * max calibration null gain)',
                    continuation_null=null_rows,
                    calibration_role='template self-consistency and numerical null; not a physical false-positive guarantee')

    def estimate(self, observation):
        if self.threshold is None or self.continuation_threshold is None or self.continuation_coverage_threshold is None:
            raise RuntimeError('Call adapt and calibrate before estimate.')
        result = super().estimate(observation)
        # If the first score peak fails protection screening, keep checking
        # later qualifying peaks rather than treating an empty window as success.
        if not result['estimates'] and not result['zero_input']:
            attempted = result['accepted_depth_m']
            planes = result['depth_scores']
            for i, row in enumerate(planes):
                left = planes[i-1]['score'] if i else -np.inf
                right = planes[i+1]['score'] if i+1 < len(planes) else -np.inf
                if row['depth_m'] == attempted or row['score'] < max(self.threshold,left,right):
                    continue
                fit = self.fit(observation,depth_m=row['depth_m'])
                checked, phase = self.check_candidates(observation,fit)
                good = [e for e in checked if e['phase_consistent']]
                if good:
                    result.update(score=fit['score'], candidates=checked, estimates=good,
                                  reference_phase_degrees=phase, accepted_depth_m=row['depth_m'])
                    break
        accepted = result['estimates']
        result['accepted'] = bool(accepted)
        result['layers'], result['continuation_audit'] = [], []
        if not accepted:
            result['accepted_depth_m'] = None
            result['accepted_depths_m'] = []
            result['stop_reason'] = 'no_first_layer_support'
            return result
        result['layers'].append(dict(depth_m=result['accepted_depth_m'], score=result['score'],
                                     estimates=accepted.copy(), acceptance='first_layer_calibration_gate'))
        # Explain the entire fitted shallow response, including candidates that
        # failed protection screening. Their coherent tails are nuisance signal,
        # not evidence for another target. Only accepted anchors create windows.
        conditioning = result['candidates'].copy()
        d0, d1, step = self.config['candidate_depths_m']
        depths = np.arange(d0, d1+step/2, step)
        while len(result['layers']) < self.config['maximum_layers']:
            after = result['layers'][-1]['depth_m']+self.config['minimum_layer_separation_m']
            eligible = [float(d) for d in depths if d >= after-1e-9]
            if not eligible:
                result['stop_reason'] = 'candidate_depth_range_exhausted'
                break
            # Retain one shallower neighbor when testing a peak at the search
            # boundary. Otherwise a declining unresolved tail becomes an
            # artificial "peak" merely because the shallower points were cut.
            context = [float(d) for d in depths if d >= after-step-1e-9]
            planes = [self.conditional_fit(observation, conditioning, d) for d in context]
            audit = dict(conditioned_depths_m=[r['depth_m'] for r in result['layers']],
                         depth_scores=[dict(depth_m=r['depth_m'], score=r['score'],
                                            conditional_explained_fraction=r.get('conditional_explained_fraction',0.)) for r in planes], candidates=[])
            result['continuation_audit'].append(audit)
            found = False
            for i, row in enumerate(planes):
                if row['depth_m'] < after-1e-9:
                    continue
                left = planes[i-1]['score'] if i else -np.inf
                right = planes[i+1]['score'] if i+1 < len(planes) else -np.inf
                if row['score'] < self.continuation_threshold or row['score'] < max(left, right):
                    continue
                if row['conditional_explained_fraction'] < self.continuation_coverage_threshold:
                    audit['candidates'].append(dict(depth_m=row['depth_m'],accepted=False,
                                                     reason='insufficient_conditional_explanation',
                                                     conditional_explained_fraction=row['conditional_explained_fraction']))
                    continue
                good, checked = self.screen_layer(observation, conditioning, row['estimates'])
                gains, coverage = self.prediction_gains(observation, conditioning, good, return_details=True) if good else ([0.]*self.config['folds'],[0.]*self.config['folds'])
                passed = bool(good and min(gains) > 0 and np.mean(gains) >= self.continuation_threshold
                              and np.mean(coverage) >= self.continuation_coverage_threshold)
                audit['candidates'].append(dict(depth_m=row['depth_m'], candidates=checked,
                                                 layer_prediction_gains=gains, layer_prediction_coverage=coverage, accepted=passed))
                if not passed:
                    continue  # A rejected peak must not prevent deeper searches.
                result['layers'].append(dict(depth_m=row['depth_m'], score=row['score'],
                    estimates=good, layer_prediction_gains=gains,
                    conditional_explained_fraction=row['conditional_explained_fraction'],
                    acceptance='conditional_increment_and_prediction'))
                accepted.extend(good)
                conditioning.extend(checked)
                found = True
                break
            if not found:
                result['stop_reason'] = 'no_additional_supported_layer'
                break
        else:
            result['stop_reason'] = 'maximum_layers_reached'
        result['accepted_depths_m'] = [r['depth_m'] for r in result['layers']]
        result['continuation_threshold'] = self.continuation_threshold
        result['continuation_coverage_threshold'] = self.continuation_coverage_threshold
        return result


UnifiedProtector = MultilayerProtector
