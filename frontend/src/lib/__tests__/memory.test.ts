import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import * as api from "@/lib/api";
import {
  getCopilotStoreState,
  hydrateCopilotStore,
  resetCopilotChat,
  resetCopilotStoreForTests,
  sendCopilotMessage,
} from "@/lib/copilotStore";
import {
  applyMemoryOps,
  loadCopilotMemorySession,
  MEMORY_MAX_ITEMS,
  saveCopilotMemorySession,
} from "@/lib/storage";

describe("copilot memory storage and store", () => {
  beforeEach(() => {
    window.sessionStorage.clear();
    resetCopilotStoreForTests();
  });

  afterEach(() => {
    vi.restoreAllMocks();
  });

  it("applies add, in-place overwrite, and FIFO eviction", () => {
    const base = Array.from({ length: MEMORY_MAX_ITEMS }, (_, idx) => ({
      id: `m${idx + 1}`,
      text: `Gusto ${idx + 1}`,
    }));

    const updated = applyMemoryOps(base, [
      { op: "overwrite", id: "m2", text: "Gusto 2 enriquecido" },
      { op: "add", id: "m21", text: "Gusto 21" },
    ]);

    expect(updated).toHaveLength(MEMORY_MAX_ITEMS);
    expect(updated[0]).toEqual({ id: "m2", text: "Gusto 2 enriquecido" });
    expect(updated[updated.length - 1]).toEqual({ id: "m21", text: "Gusto 21" });
  });

  it("persists memory across reloads, sends it on next turn, survives chat reset, and clears on backend restart", async () => {
    vi.spyOn(api, "getHealth").mockResolvedValue({
      status: "ok",
      boot_id: "boot-1",
      catalog_size: 100,
    });
    const streamSpy = vi
      .spyOn(api, "copilotAgentStream")
      .mockResolvedValueOnce({
        reply: "Dale, lo tengo en cuenta.",
        fallback: false,
        films: {},
        memory_ops: [{ op: "add", id: "m1", text: "Evita el gore extremo" }],
      })
      .mockResolvedValueOnce({
        reply: "Anotado.",
        fallback: false,
        films: {},
        memory_ops: [{ op: "overwrite", id: "m1", text: "Evita el gore extremo y los jump scares" }],
      });

    hydrateCopilotStore();
    await sendCopilotMessage("No soporto el gore extremo");

    expect(getCopilotStoreState().memory).toEqual([
      { id: "m1", text: "Evita el gore extremo" },
    ]);
    expect(loadCopilotMemorySession()?.items).toEqual([
      { id: "m1", text: "Evita el gore extremo" },
    ]);

    // Clearing chat messages keeps session taste memory intact
    resetCopilotChat();
    expect(getCopilotStoreState().messages).toEqual([]);
    expect(getCopilotStoreState().memory).toEqual([
      { id: "m1", text: "Evita el gore extremo" },
    ]);

    // Simulate page reload (F5) with same backend boot_id
    resetCopilotStoreForTests();
    hydrateCopilotStore();
    await vi.waitFor(() => {
      expect(getCopilotStoreState().bootId).toBe("boot-1");
    });
    expect(getCopilotStoreState().memory).toEqual([
      { id: "m1", text: "Evita el gore extremo" },
    ]);

    // Next turn sends accumulated memory and applies overwrite
    await sendCopilotMessage("Tampoco me gustan los jump scares");
    expect(streamSpy).toHaveBeenNthCalledWith(
      2,
      [{ role: "user", content: "Tampoco me gustan los jump scares" }],
      expect.any(Function),
      [{ id: "m1", text: "Evita el gore extremo" }],
    );
    expect(getCopilotStoreState().memory).toEqual([
      { id: "m1", text: "Evita el gore extremo y los jump scares" },
    ]);

    // Simulate backend restart (new boot_id) -> memory is wiped
    vi.spyOn(api, "getHealth").mockResolvedValueOnce({
      status: "ok",
      boot_id: "boot-2",
      catalog_size: 100,
    });
    saveCopilotMemorySession({
      bootId: "boot-1",
      items: [{ id: "m1", text: "Evita el gore extremo y los jump scares" }],
    });
    resetCopilotStoreForTests();
    hydrateCopilotStore();
    await vi.waitFor(() => {
      expect(getCopilotStoreState().bootId).toBe("boot-2");
    });
    expect(getCopilotStoreState().memory).toEqual([]);
    expect(loadCopilotMemorySession()).toBeNull();
  });
});
