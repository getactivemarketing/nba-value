// frontend/src/components/edge/NightlyCard.tsx
import { Link } from 'react-router-dom';
import type { NightlyCard as Card, NightlyLeg, NightlyNews, NightlyParlay, NightlyRecord, NightlyResponse } from '@/types/edge';
import { bookLabel, fmtAmerican, fmtEv } from '@/lib/edgeFormat';
import { FormCell } from './FormCell';

const fmtTime = (iso: string) => new Date(iso).toLocaleTimeString([], { hour: 'numeric', minute: '2-digit' });
const fmtUnits = (u: number) => `${u >= 0 ? '+' : ''}${u.toFixed(1)}u`;

function ResultBadge({ result }: { result: string | null }) {
  if (!result) return <span className="text-[#475569]">–</span>;
  const [txt, cls] = result === 'win' ? ['W', 'text-[#4ade80]'] : result === 'loss' ? ['L', 'text-[#f87171]']
    : ['P', 'text-[#94a3b8]'];
  return <span className={`font-bold ${cls}`}>{txt}</span>;
}

function LegRow({ l, rank }: { l: NightlyLeg; rank?: number }) {
  return (
    <tr className="border-b border-[#1e293b]/50">
      {rank != null && <td className="py-2 pr-2 font-mono text-[#64748b]">{rank}</td>}
      <td className="py-2">
        <div className="text-[#f1f5f9]">{l.bet}</div>
        <Link to={`/edge/odds/${l.event_id}?market=${l.market}`} className="text-[10px] text-[#64748b] font-mono hover:underline">
          {l.matchup} · {fmtTime(l.commence_time)}
        </Link>
      </td>
      <td className="py-2 text-[#94a3b8] font-mono text-xs">{bookLabel(l.book)}</td>
      <td className="py-2 text-center font-mono text-[#f1f5f9]">{fmtAmerican(l.price)}</td>
      <td className="py-2 text-center font-mono text-xs text-[#a4e6ff]">{fmtEv(l.ev)}</td>
      <td className="py-2 text-center font-mono text-xs"><FormCell form={l.form} flag={false} fairProb={l.fair_prob} /></td>
      <td className="py-2 text-center font-mono text-xs"><ResultBadge result={l.result} /></td>
    </tr>
  );
}

const Head = ({ rank }: { rank?: boolean }) => (
  <thead>
    <tr className="text-left text-[10px] text-[#64748b] uppercase font-bold tracking-widest border-b border-[#1e293b]">
      {rank && <th className="pb-2" />}<th className="pb-2">Bet</th><th className="pb-2">Book</th>
      <th className="pb-2 text-center">Price</th><th className="pb-2 text-center">EV</th>
      <th className="pb-2 text-center">L10</th><th className="pb-2 text-center">Result</th>
    </tr>
  </thead>
);

function LegTable({ legs, rank }: { legs: NightlyLeg[]; rank?: boolean }) {
  return (
    <div className="overflow-x-auto">
      <table className="w-full text-sm">
        <Head rank={rank} />
        <tbody>{legs.map((l, i) => <LegRow key={`${l.event_id}-${l.bet}`} l={l} rank={rank ? i + 1 : undefined} />)}</tbody>
      </table>
    </div>
  );
}

function ParlayBox({ p }: { p: NightlyParlay }) {
  return (
    <div className="mt-4 rounded-lg border border-[#a4e6ff]/30 bg-[#a4e6ff]/5 p-3">
      <div className="flex flex-wrap items-baseline justify-between gap-2">
        <div className="text-sm font-bold text-[#f1f5f9]">{p.legs.length}-leg parlay at {bookLabel(p.book)}</div>
        <div className="font-mono">
          <span className="text-lg font-bold text-[#a4e6ff]">{fmtAmerican(p.american)}</span>
          {p.result && <span className="ml-2"><ResultBadge result={p.result} /></span>}
        </div>
      </div>
      <div className="mt-1 text-xs text-[#94a3b8]">
        The market gives it a {Math.round(p.hit_prob * 100)}% chance it hits. Most nights it loses, so bet small.
      </div>
      <div className="mt-2 overflow-x-auto">
        <table className="w-full text-sm"><Head />
          <tbody>{p.legs.map((l) => <LegRow key={`p-${l.event_id}-${l.bet}`} l={l} />)}</tbody>
        </table>
      </div>
    </div>
  );
}

const SubLabel = ({ children }: { children: React.ReactNode }) => (
  <div className="text-[10px] uppercase font-bold tracking-widest text-[#64748b] mb-1">{children}</div>
);

/** A card by wave when it has any; otherwise the old single Top 5 table. */
function CardBody({ card }: { card: Card }) {
  const waves = (card.waves ?? []).filter((w) => w.legs.length > 0);
  return (
    <>
      {waves.length > 0 ? waves.map((w) => (
        <div key={w.wave} className="mt-3 first:mt-0">
          <SubLabel>{w.locked_at ? `Locked ${fmtTime(w.locked_at)}` : `Locks ${fmtTime(w.locks_at)}`}</SubLabel>
          <LegTable legs={w.legs} />
        </div>
      )) : (
        <>
          {card.legacy && <SubLabel>Top 5 · {card.slate_date}</SubLabel>}
          <LegTable legs={card.top} rank />
        </>
      )}
      {card.parlay && <ParlayBox p={card.parlay} />}
    </>
  );
}

function InjuryReport({ news }: { news: NightlyNews[] }) {
  const teams: { team: string; text: string }[] = [];
  for (const n of news) {  // server order: by game, team, worst status first
    const t = teams[teams.length - 1];
    const part = `${n.status}: ${n.player}`;
    if (t && t.team === n.team) t.text += ` · ${part}`;
    else teams.push({ team: n.team, text: part });
  }
  return (
    <div className="mt-3">
      <SubLabel>Injury report</SubLabel>
      <ul className="mt-1 space-y-0.5 text-xs font-mono text-[#94a3b8]">
        {teams.map((t) => (
          <li key={t.team}><span className="text-[#f1f5f9]">{t.team}</span> <span>{t.text}</span></li>
        ))}
      </ul>
    </div>
  );
}

const fmtRecord = (r: NightlyRecord) =>
  `${r.top.wins}-${r.top.losses} (${fmtUnits(r.top.units)}) · parlays ${r.parlay.wins} of ${r.parlay.n} hit (${fmtUnits(r.parlay.units)})`;

export function NightlyCard({ data }: { data: NightlyResponse }) {
  const { tonight, history, record, legacy_record, next_lock_at } = data;
  const last = history[0];
  const hasTonight = !!tonight && (tonight.top.length > 0 || (tonight.waves ?? []).some((w) => w.legs.length > 0));
  const showLegacy = legacy_record && legacy_record.top.n > 0 && legacy_record.first && legacy_record.last;
  return (
    <section className="mt-8 rounded-lg border border-[#1e293b] bg-[#0b0e14] p-4">
      <h2 className="text-base font-black font-mono text-[#f1f5f9]">Tonight's Picks</h2>
      <p className="mt-1 text-xs text-[#94a3b8]">
        One pick per game, locked 30 minutes before tip, after the injury report. Likely winners (55%+) first, 5+ books
        behind the price, no cold picks, no player who may sit, no price seen before news on his team.
      </p>
      {hasTonight && tonight && <div className="mt-3"><CardBody card={tonight} /></div>}
      {data.news_stale && (
        <div className="mt-3 text-xs font-mono text-[#fbbf24]">
          Picks on hold: the injury report is unavailable. Picks only go out once it is back.
        </div>
      )}
      {(data.news ?? []).length > 0 && <InjuryReport news={data.news ?? []} />}
      {next_lock_at && (
        <div className="mt-3 text-xs font-mono text-[#94a3b8]">Next picks lock at {fmtTime(next_lock_at)}</div>
      )}
      {!hasTonight && last && (
        <div className="mt-3">
          <SubLabel>Last slate · {last.slate_date}</SubLabel>
          <CardBody card={last} />
        </div>
      )}
      {(record.top.n > 0 || record.parlay.n > 0) && (
        <div className="mt-3 text-xs font-mono text-[#94a3b8]">Record: picks {fmtRecord(record)}</div>
      )}
      {showLegacy && (
        <div className="mt-1 text-xs font-mono text-[#64748b]">
          Top 5 (retired, {legacy_record.first}–{legacy_record.last}): {fmtRecord(legacy_record)}
        </div>
      )}
    </section>
  );
}
