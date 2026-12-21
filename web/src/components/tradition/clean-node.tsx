"use client";

import { Handle, Position, type Node, type NodeProps } from "@xyflow/react";
import { memo, type ReactElement } from "react";
import { Ar } from "@/components/arabic";
import type { CleanNode } from "@/lib/bundle-views";
import { formatDeath } from "@/lib/labels";

export type CleanNodeData = {
  node: CleanNode;
  displayLabel: string;
  displayLang: "ar" | "en";
  tooltipBooks: string[];
  isSelected: boolean;
  hasSecondary: boolean;
  onSelect: (targetKey: string) => void;
  onExpand: (expandId: string) => void;
  onHover: (key: string | null) => void;
};

export type CleanFlowNode = Node<CleanNodeData, "clean">;

const EMPHASIS_FRAME: Record<CleanNode["emphasis"], string> = {
  convergence: "border-2 border-lapis bg-lapis-soft",
  candidate: "border-[1.5px] border-lapis bg-paper-raised",
  spider: "border-[1.5px] border-ochre bg-ochre-soft",
  none: "border border-rule bg-paper-raised hover:border-ink-faint",
};

function frameClass(node: CleanNode, isSelected: boolean): string {
  const base =
    "relative flex h-full w-full cursor-pointer flex-col items-center justify-center rounded-md px-2 py-1.5 text-center transition-colors";
  let frame: string;
  if (node.kind === "prophet") {
    frame = "border-2 border-ink bg-paper-raised";
  } else if (node.kind === "gap") {
    frame = "border border-dashed border-ink-faint bg-paper-sunk";
  } else if (node.kind === "collapsed_chain" || node.kind === "collapsed_leaves") {
    frame = "border border-dashed border-lapis/60 bg-lapis/5 hover:bg-lapis/10";
  } else {
    frame = EMPHASIS_FRAME[node.emphasis];
  }
  const ring = isSelected ? "ring-[3px] ring-lapis ring-offset-2 ring-offset-paper-sunk" : "";
  return `${base} ${frame} ${ring}`;
}

function CleanNodeViewImpl({ data }: NodeProps<CleanFlowNode>): ReactElement {
  const { node, displayLabel, displayLang, tooltipBooks, isSelected, hasSecondary, onSelect, onExpand, onHover } = data;
  const death = formatDeath(node.deathAh);

  const handleClick = (): void => {
    if (node.expandId !== undefined) {
      onExpand(node.expandId);
    } else if (node.targetKey !== null) {
      onSelect(node.targetKey);
    }
  };

  return (
    <>
      <Handle type="target" position={Position.Top} className="bundle-handle" isConnectable={false} />
      <button
        type="button"
        data-node-key={node.targetKey ?? node.key}
        aria-pressed={isSelected}
        onClick={handleClick}
        onMouseEnter={() => onHover(node.key)}
        onMouseLeave={() => onHover(null)}
        title={
          node.expandId
            ? `Click to expand (${displayLabel})`
            : [displayLabel, death, ...tooltipBooks].filter(Boolean).join(" · ")
        }
        className={frameClass(node, isSelected)}
      >
        {node.kind === "collapsed_chain" || node.kind === "collapsed_leaves" ? (
          <span className="text-[11.5px] font-semibold leading-tight text-lapis">{displayLabel}</span>
        ) : node.kind === "gap" ? (
          <span className="text-[11.5px] italic leading-tight text-ink-muted">{displayLabel}</span>
        ) : node.kind === "prophet" ? (
          displayLang === "en" ? (
            <span className="text-[12.5px] font-bold leading-tight text-ink">{displayLabel}</span>
          ) : (
            <Ar className="text-[14.5px] font-bold leading-tight">{displayLabel}</Ar>
          )
        ) : (
          <>
            {hasSecondary ? (
              <span
                aria-label="Has secondary teacher"
                title="Hover or click to see secondary teacher"
                className="absolute top-1.5 right-1.5 h-1.5 w-1.5 rounded-full bg-ochre"
              />
            ) : null}
            {displayLang === "en" ? (
              <span className="line-clamp-2 w-full break-words text-[11.5px] font-medium leading-[1.25] text-ink">
                {displayLabel}
              </span>
            ) : (
              <Ar className="line-clamp-2 w-full text-[13.5px] font-medium leading-[1.35] text-ink">{displayLabel}</Ar>
            )}
            {death !== null ? (
              <span className="mt-1 text-[11px] leading-none tabular-nums text-ink-faint">{death}</span>
            ) : null}
          </>
        )}
      </button>
      <Handle type="source" position={Position.Bottom} className="bundle-handle" isConnectable={false} />
    </>
  );
}

export const CleanNodeView = memo(CleanNodeViewImpl);
