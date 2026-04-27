import json
from pathlib import Path
from typing import List, Optional
from dataclasses import dataclass, field, asdict
import threading

from gam_langgraph.state.schemas import Page


@dataclass
class MemoryState:
    """State containing all memory abstracts."""
    abstracts: List[str] = field(default_factory=list)


class InMemoryPageStore:
    """
    In-memory page storage (no disk I/O).

    Mirrors the interface of PersistentPageStore and original GAM's InMemoryPageStore.
    Useful for benchmarks where persistence is unnecessary and speed matters.
    """

    def __init__(self):
        self._pages: List[Page] = []
        self._lock = threading.Lock()

    def add(self, page: Page) -> None:
        """Add a page."""
        with self._lock:
            self._pages.append(page)

    def load(self) -> List[Page]:
        """Return all pages."""
        with self._lock:
            return list(self._pages)

    def get(self, index: int) -> Optional[Page]:
        """Get a page by index."""
        with self._lock:
            if 0 <= index < len(self._pages):
                return self._pages[index]
            return None

    def get_next_id(self) -> str:
        """Atomic generation of the next page ID (thread-safe length check)."""
        with self._lock:
            return str(len(self._pages))

    def clear(self) -> None:
        """Clear all pages."""
        with self._lock:
            self._pages = []


class InMemoryMemoryStore:
    """
    In-memory memory (abstracts) storage (no disk I/O).

    Mirrors the interface of PersistentMemoryStore and original GAM's InMemoryMemoryStore.
    """

    def __init__(self):
        self._state = MemoryState()
        self._lock = threading.Lock()

    def add(self, abstract: str) -> None:
        """Add a unique abstract."""
        with self._lock:
            if abstract and abstract not in self._state.abstracts:
                self._state.abstracts.append(abstract)

    def load(self) -> MemoryState:
        """Return the memory state."""
        with self._lock:
            return self._state

    def clear(self) -> None:
        """Clear all memory."""
        with self._lock:
            self._state = MemoryState()


class PersistentPageStore:
    """
    File-based page storage.
    
    Matches original: gam/schemas/page.py InMemoryPageStore
    
    Usage:
        store = PersistentPageStore(".gam_runtime/pages")
        store.add(page)
        pages = store.load()
        page = store.get(0)
    """
    
    def __init__(self, dir_path: str = ".gam_runtime/pages"):
        self.dir_path = Path(dir_path)
        self.dir_path.mkdir(parents=True, exist_ok=True)
        self._pages: List[Page] = []
        self._lock = threading.Lock()
        self._load_from_disk()
    
    def _load_from_disk(self):
        """Load pages from disk on initialization."""
        with self._lock:
            pages_file = self.dir_path / "pages.json"
            if pages_file.exists():
                try:
                    with open(pages_file, "r") as f:
                        data = json.load(f)
                        self._pages = [Page(**p) for p in data]
                except Exception as e:
                    print(f"Error loading pages: {e}")
                    self._pages = []
    
    def _save_to_disk(self):
        """Persist pages to disk."""
        # Lock is expected to be held by caller
        pages_file = self.dir_path / "pages.json"
        try:
            with open(pages_file, "w") as f:
                json.dump([p.model_dump() for p in self._pages], f, indent=2)
        except Exception as e:
            print(f"Error saving pages: {e}")
    
    def add(self, page: Page) -> None:
        """Add a page and persist."""
        with self._lock:
            self._pages.append(page)
            self._save_to_disk()
    
    def load(self) -> List[Page]:
        """Return all pages."""
        with self._lock:
            return list(self._pages)
    
    def get(self, index: int) -> Optional[Page]:
        """Get a page by index."""
        with self._lock:
            if 0 <= index < len(self._pages):
                return self._pages[index]
            return None

    def get_next_id(self) -> str:
        """Atomic generation of the next page ID (thread-safe length check)."""
        with self._lock:
            return str(len(self._pages))
    
    def clear(self) -> None:
        """Clear all pages."""
        with self._lock:
            self._pages = []
            self._save_to_disk()


class PersistentMemoryStore:
    """
    File-based memory (abstracts) storage.
    
    Matches original: gam/schemas/memory.py InMemoryMemoryStore
    
    Usage:
        store = PersistentMemoryStore(".gam_runtime/memory")
        store.add("New abstract")
        state = store.load()
        print(state.abstracts)
    """
    
    def __init__(self, dir_path: str = ".gam_runtime/memory"):
        self.dir_path = Path(dir_path)
        self.dir_path.mkdir(parents=True, exist_ok=True)
        self._state = MemoryState()
        self._lock = threading.Lock()
        self._load_from_disk()
    
    def _load_from_disk(self):
        """Load memory state from disk."""
        with self._lock:
            memory_file = self.dir_path / "memory.json"
            if memory_file.exists():
                try:
                    with open(memory_file, "r") as f:
                        data = json.load(f)
                        self._state = MemoryState(abstracts=data.get("abstracts", []))
                except Exception as e:
                    print(f"Error loading memory: {e}")
                    self._state = MemoryState()
    
    def _save_to_disk(self):
        """Persist memory state to disk."""
        # Lock is expected to be held by caller
        memory_file = self.dir_path / "memory.json"
        try:
            with open(memory_file, "w") as f:
                json.dump(asdict(self._state), f, indent=2)
        except Exception as e:
            print(f"Error saving memory: {e}")
    
    def add(self, abstract: str) -> None:
        """Add a unique abstract."""
        with self._lock:
            if abstract not in self._state.abstracts:
                self._state.abstracts.append(abstract)
                self._save_to_disk()
    
    def load(self) -> MemoryState:
        """Return the memory state."""
        with self._lock:
            return self._state
    
    def clear(self) -> None:
        """Clear all memory."""
        with self._lock:
            self._state = MemoryState()
            self._save_to_disk()
