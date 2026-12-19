// @vitest-environment jsdom
import { cleanup, render, screen } from '@testing-library/react';
import { MemoryRouter } from 'react-router-dom';
import { afterEach, describe, expect, it } from 'vitest';
import { NightlyCard } from './NightlyCard';
import type { NightlyLeg, NightlyResponse } from '@/types/edge';

afterEach(cleanup);

const leg = (o: Partial<NightlyLeg>): NightlyLeg => ({
  event_id: 'g1', matchup: 'Boston Celtics @ Toronto Raptors', commence_time: '2026-11-12T00:10:00+00:00',
  market: 'player_rebounds', market_label: 'Rebounds', player: 'Jayson Tatum', side: 'under', line: 7.5,
  bet: 'Jayson Tatum Under 7.5 Rebounds', book: 'betmgm', price: -115, fair_prob: 0.56, ev: 0.04, n_books: 10,
  form: { hits: 8, games: 10, rate: 0.8 }, result: null, profit_units: null, ...o,
});

const base: NightlyResponse = {
  slate_date: '2026-11-11', locks_at: null, next_lock_at: null, tonight: null, history: [],
  record: { top: { n: 0, wins: 0, losses: 0, units: 0 }, parlay: { n: 0, wins: 0, units: 0 } },
  legacy_record: { top: { n: 0, wins: 0, losses: 0, units: 0 }, parlay: { n: 0, wins: 0, units: 0 }, first: null, last: null },
};

const show = (data: NightlyResponse) => render(<MemoryRouter><NightlyCard data={data} /></MemoryRouter>);

describe('NightlyCard', () => {
  it('shows tonight\'s injury report by team, worst status first', () => {
    show({ ...base, news: [
      { event_id: 'g1', team: 'BOS', player: 'Jaylen Brown', status: 'Out', changed_at: '2026-11-11T20:00:00+00:00' },
      { event_id: 'g1', team: 'BOS', player: 'Al Horford', status: 'Questionable', changed_at: '2026-11-11T21:00:00+00:00' },
      { event_id: 'g1', team: 'TOR', player: 'RJ Barrett', status: 'Day-To-Day', changed_at: '2026-11-11T21:00:00+00:00' },
    ] });
    expect(screen.getByText('Injury report')).toBeTruthy();
    expect(screen.getByText('BOS')).toBeTruthy();
    expect(screen.getByText(/Out: Jaylen Brown · Questionable: Al Horford/)).toBeTruthy();
    expect(screen.getByText(/Day-To-Day: RJ Barrett/)).toBeTruthy();
  });

  it('says picks are on hold while the injury report is unavailable', () => {
    show({ ...base, news_stale: true });
    expect(screen.getByText(/Picks on hold: the injury report is unavailable/)).toBeTruthy();
  });

  it('shows no hold notice when news is fresh', () => {
    show({ ...base, news_stale: false });
    expect(screen.queryByText(/Picks on hold/)).toBeNull();
  });

  it('hides the injury report when there is no news', () => {
    show({ ...base, news: [] });
    expect(screen.queryByText('Injury report')).toBeNull();
  });

  it('says picks lock 30 minutes before tip after injury news', () => {
    show(base);
    expect(screen.getByText(/locked 30 minutes before tip, after the injury report/)).toBeTruthy();
  });

  it('says when the next picks lock', () => {
    show({ ...base, next_lock_at: '2026-11-11T23:10:00+00:00' });
    expect(screen.getByText("Tonight's Picks")).toBeTruthy();
    expect(screen.getByText(/Next picks lock at/)).toBeTruthy();
  });

  it('groups tonight by wave', () => {
    const w = (n: number, bet: string) => ({ wave: n, locks_at: '2026-11-11T23:10:00+00:00',
      locked_at: '2026-11-11T23:11:00+00:00', legs: [leg({ event_id: `g${n}`, bet })] });
    show({ ...base, tonight: { slate_date: '2026-11-11', locked_at: '2026-11-11T23:11:00+00:00', top: [], parlay: null,
      waves: [w(1, 'Pick One'), w(2, 'Pick Two')] } });
    expect(screen.getAllByText(/^Locked /).length).toBe(2);
    expect(screen.getByText('Pick One')).toBeTruthy();
    expect(screen.getByText('Pick Two')).toBeTruthy();
  });

  it('labels a legacy-only slate Top 5 and shows the retired record only when graded', () => {
    const legacy = { n: 10, wins: 6, losses: 4, units: 1.2 };
    show({ ...base, tonight: { slate_date: '2026-11-11', locked_at: '2026-11-11T23:10:00+00:00', top: [leg({})],
      parlay: null, legacy: true, waves: [] },
      legacy_record: { top: legacy, parlay: { n: 2, wins: 1, units: 3 }, first: '2026-10-01', last: '2026-11-20' } });
    expect(screen.getByText(/Top 5 · 2026-11-11/)).toBeTruthy();
    expect(screen.getByText(/Top 5 \(retired, 2026-10-01–2026-11-20\): 6-4/)).toBeTruthy();
  });

  it('lists the top picks with their L10 and the parlay with its hit chance', () => {
    const legs = [leg({}), leg({ event_id: 'g2', player: 'Al Horford', bet: 'Al Horford Under 0.5 Threes', price: 200 })];
    show({ ...base, tonight: { slate_date: '2026-11-11', locked_at: '2026-11-11T23:10:00+00:00', top: legs,
      parlay: { book: 'betmgm', legs, decimal: 5.6, american: 460, hit_prob: 0.168, ev: 0.04, result: null, profit_units: null } } });
    expect(screen.getAllByText('Jayson Tatum Under 7.5 Rebounds').length).toBe(2);
    expect(screen.getAllByText('8/10').length).toBeGreaterThan(0);
    expect(screen.getByText('+460')).toBeTruthy();
    expect(screen.getByText(/17% chance it hits/)).toBeTruthy();
    expect(screen.getByText(/2-leg parlay at BetMGM/)).toBeTruthy();
  });

  it('shows results and the running record', () => {
    show({ ...base, tonight: { slate_date: '2026-11-11', locked_at: '2026-11-11T23:10:00+00:00',
      top: [leg({ result: 'win', profit_units: 0.87 })], parlay: null },
      record: { top: { n: 20, wins: 12, losses: 8, units: 3.4 }, parlay: { n: 4, wins: 1, units: 18.2 } } });
    expect(screen.getByText('W')).toBeTruthy();
    expect(screen.getByText(/12-8 \(\+3\.4u\)/)).toBeTruthy();
    expect(screen.getByText(/1 of 4 hit \(\+18\.2u\)/)).toBeTruthy();
  });
});
