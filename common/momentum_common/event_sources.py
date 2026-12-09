"""Canonical event owners shared by independently configured model profiles."""
from copy import copy, deepcopy
from dataclasses import replace

from production.security_identity import source_security, artifact_key
from production.realtime.price_features import PRICE_FEATURES


def configure_event_sources(system):
    groups = {}
    for stock in system.stocks:
        groups.setdefault(stock.source_security, []).append(stock)
    for physical, stocks in groups.items():
        owner = next((stock for stock in stocks if stock.security == physical), stocks[0])
        active = [stock for stock in stocks if stock.enabled]
        from production.database.prediction_identity import prediction_flag
        flags = [prediction_flag(stock) for stock in active]
        if len(flags) != len(set(flags)):
            raise ValueError(f'{physical}: active profiles must have distinct no_2_minutes flags')
        for stock in active:
            if stock.calculation_contract_components != owner.calculation_contract_components:
                raise ValueError(f"{stock.security}: shared Outliers require matching source calculation settings")
        canonical = deepcopy(owner)
        canonical.security = canonical.source_security = physical
        canonical.raw = deepcopy(owner.raw)
        canonical.raw.update(security=physical, source_security=physical,
                             state_file=str(system.paths['runtime_state'] / f'{artifact_key(physical)}.xlsx'))
        features = tuple(dict.fromkeys(name for stock in active or stocks for name in stock.rf.features))
        canonical.rf = replace(owner.rf, features=features, target='Y_hat_at_p_t_plus_2')
        canonical.raw['rf'] = {**canonical.raw['rf'], 'features': list(features), 'target': canonical.rf.target}
        canonical.training_cache = system.paths['training_cache'] / artifact_key(physical)
        canonical.raw['prediction_delay_minutes'] = canonical.rf.forward_minutes
        canonical.raw['shared_outliers'] = True
        for stock in stocks:
            stock.event_config = canonical
            stock.raw['shared_outliers'] = True


def preparation_config(stock):
    """Keep the requested window, but write labels and events under their owner."""
    canonical = getattr(stock, 'event_config', stock)
    if canonical is stock:
        return stock
    result = deepcopy(canonical)
    result.training = deepcopy(stock.training)
    result.warmup_days = stock.warmup_days
    result.training_cache = canonical.training_cache
    return result


def event_groups(system):
    groups = {}
    for stock in system.enabled():
        key = source_security(stock.security)
        groups.setdefault(key, []).append(stock)
    return [(stocks[0].event_config, stocks) for stocks in groups.values()]


def detection_config(owner):
    """Detect source events independently of each model's selected columns."""
    result = copy(owner)
    result.rf = replace(owner.rf, features=("diff1", *sorted(PRICE_FEATURES)))
    return result
