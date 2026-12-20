"""Separate source tests from checks of an installed distribution."""
import pytest


def pytest_addoption(parser):
    parser.addoption('--installed', action='store_true', help='Run isolated installed-package subprocess checks')
    parser.addoption('--fail-on-skip', action='store_true',
                     help='Require all selected optional integration tests to execute')


def pytest_sessionfinish(session, exitstatus):
    if session.config.getoption('--fail-on-skip') and not exitstatus:
        reporter = session.config.pluginmanager.get_plugin('terminalreporter')
        if reporter is None or reporter.stats.get('skipped'):
            session.exitstatus = pytest.ExitCode.TESTS_FAILED


def pytest_collection_modifyitems(config, items):
    if not config.getoption('--installed'):
        skip = pytest.mark.skip(reason='Use --installed after installing the candidate wheel')
        for item in items:
            if 'installed' in item.keywords:
                item.add_marker(skip)
