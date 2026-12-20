export function GameBrand({
  tank = false,
  hide = false,
  vault = false,
}: {
  tank?: boolean;
  hide?: boolean;
  vault?: boolean;
}) {
  return (
    <div className="brand">
      <svg viewBox="0 0 54 46" aria-hidden="true">
        <path d="M0 43 25 3H39L53 43H23L29 33H37L31 15 14 43Z" />
      </svg>
      AGON
      <select
        aria-label="Game"
        value={vault ? "vault" : hide ? "hide" : tank ? "tank" : "velocity"}
        onChange={(e) => (location.hash = e.target.value)}
      >
        <option value="velocity">Velocity</option>
        <option value="tank">Tank Arena</option>
        <option value="hide">Hide &amp; Seek</option>
        <option value="vault">Sequence Vault</option>
      </select>
    </div>
  );
}
