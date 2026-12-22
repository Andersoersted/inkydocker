interface BrandLogoProps {
  onClick?: () => void
}

export function BrandLogo({ onClick }: BrandLogoProps) {
  const content = (
    <>
      <svg
        className="h-9 w-9 shrink-0"
        viewBox="0 0 64 64"
        fill="none"
        aria-hidden="true"
      >
        <defs>
          <clipPath id="brand-sky-clip">
            <rect x="19" y="23" width="32" height="23" rx="2" />
          </clipPath>
        </defs>
        <g transform="translate(6 12) rotate(-13 18 14)">
          <rect width="35" height="27" rx="5" fill="#197c76" />
        </g>
        <g transform="translate(12 11) rotate(-5 19 14)">
          <rect width="37" height="28" rx="5" fill="#f7bb41" />
        </g>
        <rect
          x="13"
          y="17"
          width="44"
          height="35"
          rx="6.5"
          fill="var(--color-stone-900)"
          stroke="var(--color-surface)"
          strokeWidth="2"
        />
        <rect x="16.5" y="20.5" width="37" height="28" rx="3.5" fill="#fffcf4" />
        <g clipPath="url(#brand-sky-clip)">
          <rect x="19" y="23" width="32" height="23" rx="2" fill="var(--color-action)" />
          <circle cx="27.5" cy="30.5" r="3.3" fill="#fffcf4" />
          <path
            d="M19 46 L29.5 35.5 L37 42.2 L43.8 33.5 L51 43 V46 Z"
            fill="#94b1df"
            opacity="0.7"
          />
          <path
            d="M19 46 L28 38 L34.8 43.2 L42 35.5 L51 46 Z"
            fill="#fffcf4"
          />
        </g>
        <circle cx="22.5" cy="57" r="2.1" fill="var(--color-stone-900)" />
        <circle cx="28.75" cy="57" r="2.1" fill="var(--color-action)" />
        <circle cx="35" cy="57" r="2.1" fill="#197c76" />
        <circle cx="41.25" cy="57" r="2.1" fill="#f7bb41" />
        <circle cx="47.5" cy="57" r="2.1" fill="#e04f3e" />
      </svg>
      <span className="flex flex-col leading-none">
        <span className="text-[1.22rem] font-bold tracking-[-.05em] text-stone-900">
          Inky<span className="text-action">Docker</span>
        </span>
        <span className="mt-0.5 text-[10px] font-medium tracking-[.06em] text-stone-500 uppercase">
          E-Ink Studio
        </span>
      </span>
    </>
  )

  if (!onClick) {
    return <div className="flex items-center gap-2.5">{content}</div>
  }
  return (
    <button
      type="button"
      onClick={onClick}
      className="flex items-center gap-2.5 rounded-xl px-1 py-0.5 text-left transition hover:opacity-90"
      aria-label="InkyDocker home"
    >
      {content}
    </button>
  )
}
