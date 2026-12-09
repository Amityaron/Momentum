"""Require rebuilt shared Outliers before training with new rolling Stage inputs."""

def require_stage_preparation(repository, config):
    if config.calculations['stage'].get('history_mode') != 'rolling_trading':
        return
    owner = getattr(config, 'event_config', config)
    if owner.security == config.security:
        source = repository
    else:
        from production.database.repositories import RuntimeRepository
        source = RuntimeRepository(repository.connection, owner)
    record = source.get_state('historical_bootstrap') or {}
    expected = owner.raw.get('calculation_contract')
    if not expected or record.get('calculation_contract') != expected:
        raise ValueError('STAGE_HISTORY_REBUILD_REQUIRED: rebuild historical Outliers with training.mode: auto or bootstrap before SQL-only RF training')
