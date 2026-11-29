"""Reuse observed timestamps across threshold candidates on the same training partition."""

from functools import lru_cache

from pix_framework.discovery.resource_calendar_and_performance.crisp.factory import CalendarFactory
from pix_framework.discovery.resource_calendar_and_performance.crisp.resource_activity_performance import (
    compute_activity_durations_without_off_duty,
)
from pix_framework.discovery.resource_calendar_and_performance.resource_activity_performance import (
    ActivityResourceDistribution, ResourceDistribution,
)
from pix_framework.statistics.distribution import get_best_fitting_distribution
from pix_framework.discovery.resource_model import ResourceModel, discover_resource_model


class PooledCalendarDiscovery:
    def __init__(self, event_log, log_ids, profiles):
        self.log = event_log
        self.ids = log_ids
        self.durations = {}
        self.profile_ids = {resource.id: p.id for p in profiles for resource in p.resources}
        # Each resolution needs different granule counts. Bound retained training data.
        self.factory = lru_cache(maxsize=2)(self._register_timestamps)

    def _register_timestamps(self, granularity):
        factory = CalendarFactory(granularity)
        ids = self.ids
        columns = self.log[[ids.resource, ids.activity, ids.start_time, ids.end_time]]
        for resource, activity, start, end in columns.itertuples(index=False, name=None):
            profile = self.profile_ids[resource]
            factory.check_date_time(profile, activity, start)
            factory.check_date_time(profile, activity, end)
        return factory

    def fit(self, params, profiles):
        # PIX resets the accepted/discarded granules for each threshold combination.
        calendars = self.factory(params.granularity).build_weekly_calendars(
            params.confidence, params.support, params.participation
        )
        if any(calendars.get(p.id) is None or calendars[p.id].is_empty() for p in profiles):
            # PIX handles missing profiles, pooled fallback schedules and 24/7 defaults.
            return discover_resource_model(self.log, self.ids, params, provided_profiles=profiles)
        schedules = []
        for profile in profiles:
            calendar = calendars[profile.id]
            calendar.calendar_id = f"{profile.id}_calendar"
            schedules.append(calendar)
            for resource in profile.resources:
                resource.calendar_id = calendar.calendar_id
        distributions = self._fit_distributions(profiles, schedules)
        if not distributions:
            raise AssertionError("No activity resource distributions found")
        return ResourceModel(profiles, schedules, distributions)

    def _fit_distributions(self, profiles, schedules):
        by_activity = {}
        for profile, calendar in zip(profiles, schedules):
            # Keep one set of observed durations per pool. A threshold change often
            # leaves most pools' weekly intervals unchanged.
            intervals = tuple(
                tuple((shift.start, shift.end) for shift in calendar.work_intervals[day])
                for day in range(7)
            )
            cached = self.durations.get(profile.id)
            if cached is None or cached[0] != intervals:
                ids = self.ids
                events = self.log[
                    self.log[ids.resource].isin([resource.id for resource in profile.resources])
                    & self.log[ids.activity].isin(profile.resources[0].assigned_tasks)
                ]
                durations = {
                    activity: compute_activity_durations_without_off_duty(group, ids, calendar)
                    for activity, group in events.groupby(ids.activity)
                }
                self.durations[profile.id] = intervals, durations
            else:
                durations = cached[1]
            # PIX samples candidate distributions while fitting. Refit for every
            # candidate in the original order, even on a duration-cache hit.
            for activity, values in durations.items():
                distribution = get_best_fitting_distribution(values).to_prosimos_distribution()
                if activity not in by_activity:
                    by_activity[activity] = ActivityResourceDistribution(activity, [])
                by_activity[activity].activity_resources_distributions.extend(
                    ResourceDistribution(resource.id, distribution) for resource in profile.resources
                )
        return list(by_activity.values())
