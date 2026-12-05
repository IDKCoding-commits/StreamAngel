# Copyright (c) 2026 Dante Edmiston. All rights reserved.
import customtkinter as ctk
import json
import threading
import urllib.request
import urllib.parse
import xml.etree.ElementTree as ET
from io import BytesIO
from html import unescape
import re
from pathlib import Path

from PIL import Image


ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")
LIBRARY_FILE = Path(__file__).with_name("library.json")


def load_library():
    try:
        if not LIBRARY_FILE.exists():
            return []
        with LIBRARY_FILE.open(encoding="utf-8") as file:
            data = json.load(file)
        return data if isinstance(data, list) else []
    except (OSError, json.JSONDecodeError):
        return []


def podcast_key(podcast):
    return podcast.get("id") or podcast.get("collectionId") or podcast.get("name")


def save_library(podcast):
    library = load_library()
    podcast_id = podcast_key(podcast)
    normalized = dict(podcast)
    normalized["id"] = podcast_id
    if any(podcast_key(item) == podcast_id for item in library):
        return False
    library.append(normalized)
    with LIBRARY_FILE.open("w", encoding="utf-8") as file:
        json.dump(library, file, indent=2)
    return True


def remove_from_library(podcast):
    podcast_id = podcast_key(podcast)
    library = [item for item in load_library() if podcast_key(item) != podcast_id]
    with LIBRARY_FILE.open("w", encoding="utf-8") as file:
        json.dump(library, file, indent=2)


class PodcastCard(ctk.CTkFrame):
    def __init__(self, master, podcast, open_album, library_changed=None):
        super().__init__(
            master,
            fg_color=("#ffffff", "#242526"),
            border_width=1,
            border_color=("#d0d0d0", "#3a3a3a"),
            corner_radius=14,
            cursor="hand2",
        )
        self.podcast = podcast
        self.open_album = open_album
        self.library_changed = library_changed
        self.grid_columnconfigure(1, weight=1)
        self._image = None

        self.image_label = ctk.CTkLabel(
            self, text="No Image", width=100, height=100, fg_color=("#e5e5e5", "#2a2a2a")
        )
        self.image_label.grid(row=0, column=0, padx=10, pady=10)
        self.title_label = ctk.CTkLabel(
            self,
            text=f"{podcast.get('artistName', 'Unknown creator')} - "
            f"{podcast.get('name', 'Untitled podcast')}",
            anchor="w",
            justify="left",
            font=ctk.CTkFont(size=16, weight="bold"),
        )
        self.title_label.grid(row=0, column=1, sticky="ew", padx=10, pady=10)
        self.library_button = ctk.CTkButton(
            self, width=34, height=34, command=self.toggle_library
        )
        self.library_button.grid(row=0, column=2, padx=(0, 10), pady=10)
        self.update_library_button()

        self._bind_double_click(self)
        self._bind_double_click(self.image_label)
        self._bind_double_click(self.title_label)
        self._load_image()

    def _bind_double_click(self, widget):
        widget.bind("<Double-Button-1>", lambda _event: self.open_album(self.podcast))

    def update_library_button(self):
        in_library = any(
            podcast_key(item) == podcast_key(self.podcast) for item in load_library()
        )
        self.library_button.configure(
            text="-" if in_library else "+",
            fg_color=("#c0392b", "#a53223") if in_library else ("#27ae60", "#00aa00"),
            hover_color=("#962d22", "#7f281d") if in_library else ("#229954", "#008800"),
        )

    def toggle_library(self):
        if any(podcast_key(item) == podcast_key(self.podcast) for item in load_library()):
            remove_from_library(self.podcast)
        else:
            save_library(self.podcast)
        self.update_library_button()
        if self.library_changed:
            self.library_changed()

    def _load_image(self):
        image_url = self.podcast.get("artworkUrl100") or self.podcast.get("image_url")
        if not image_url:
            return
        threading.Thread(target=self._fetch_image, args=(image_url,), daemon=True).start()

    def _fetch_image(self, image_url):
        try:
            request = urllib.request.Request(image_url, headers={"User-Agent": "StreamAngel/1.0"})
            with urllib.request.urlopen(request, timeout=15) as response:
                image = Image.open(BytesIO(response.read())).convert("RGB")
            self.after(0, self._set_image, image)
        except (OSError, ValueError):
            return

    def _set_image(self, image):
        if self.winfo_exists():
            self._image = ctk.CTkImage(image, size=(100, 100))
            self.image_label.configure(image=self._image, text="")


class PodcastAlbum(ctk.CTkFrame):
    def __init__(self, master, podcast, on_close):
        super().__init__(master, fg_color="transparent")
        self.podcast = podcast
        self.on_close = on_close
        self._image = None
        self._episodes = []

        ctk.CTkButton(
            self, text="← Back", width=100, height=40, command=on_close
        ).pack(anchor="w", padx=16, pady=(0, 12))

        header = ctk.CTkFrame(
            self, fg_color=("#ffffff", "#1f1f1f"), border_width=1,
            border_color=("#d0d0d0", "#444444"), corner_radius=16,
        )
        header.pack(fill="x", padx=16, pady=(0, 16))
        header.grid_columnconfigure(1, weight=1)

        self.image_label = ctk.CTkLabel(header, text="No Image", width=150, height=150)
        self.image_label.grid(row=0, column=0, padx=16, pady=16, sticky="nw")
        ctk.CTkLabel(
            header,
            text=podcast.get("name", "Untitled podcast"),
            font=ctk.CTkFont(size=24, weight="bold"),
            anchor="nw",
            justify="left",
            wraplength=700,
        ).grid(row=0, column=1, sticky="new", padx=16, pady=(20, 6))
        ctk.CTkLabel(
            header,
            text=podcast.get("artistName", "Unknown creator"),
            anchor="nw",
        ).grid(row=1, column=1, sticky="new", padx=16)
        self.description = ctk.CTkLabel(
            header, text="Loading podcast details...", anchor="nw", justify="left",
            wraplength=700,
        )
        self.description.grid(row=2, column=1, sticky="new", padx=16, pady=(8, 20))

        ctk.CTkLabel(
            self, text="Episodes", font=ctk.CTkFont(size=18, weight="bold"), anchor="w"
        ).pack(fill="x", padx=16, pady=(0, 8))
        self.episode_list = ctk.CTkScrollableFrame(
            self, fg_color=("#ffffff", "#1f1f1f"), border_width=1, corner_radius=16
        )
        self.episode_list.pack(fill="both", expand=True, padx=16, pady=(0, 16))
        self._load_image()
        threading.Thread(target=self._load_feed, daemon=True).start()

    def _load_image(self):
        image_url = self.podcast.get("artworkUrl100") or self.podcast.get("image_url")
        if image_url:
            threading.Thread(target=self._fetch_image, args=(image_url,), daemon=True).start()

    def _fetch_image(self, image_url):
        try:
            request = urllib.request.Request(image_url, headers={"User-Agent": "StreamAngel/1.0"})
            with urllib.request.urlopen(request, timeout=15) as response:
                image = Image.open(BytesIO(response.read())).convert("RGB")
            self.after(0, self._set_image, image)
        except (OSError, ValueError):
            return

    def _set_image(self, image):
        if self.winfo_exists():
            self._image = ctk.CTkImage(image, size=(150, 150))
            self.image_label.configure(image=self._image, text="")

    def _load_feed(self):
        feed_url = self.podcast.get("feedUrl")
        if not feed_url and self.podcast.get("id"):
            try:
                podcast_id = str(self.podcast["id"])
                id_match = re.search(r"(\d+)$", podcast_id)
                if id_match:
                    podcast_id = id_match.group(1)
                params = urllib.parse.urlencode({
                    "id": podcast_id, "entity": "podcast",
                })
                request = urllib.request.Request(
                    f"https://itunes.apple.com/lookup?{params}",
                    headers={"User-Agent": "StreamAngel/1.0"},
                )
                with urllib.request.urlopen(request, timeout=15) as response:
                    result = json.load(response).get("results", [])
                if result:
                    feed_url = result[0].get("feedUrl")
                    self.podcast["feedUrl"] = feed_url
            except (OSError, ValueError, TypeError):
                feed_url = None
        if not feed_url:
            self.after(0, self._show_episodes, [], "This podcast has no RSS feed.")
            return
        try:
            request = urllib.request.Request(feed_url, headers={"User-Agent": "StreamAngel/1.0"})
            with urllib.request.urlopen(request, timeout=15) as response:
                root = ET.fromstring(response.read())
            channel = next(
                (element for element in root.iter() if _xml_name(element.tag) == "channel"),
                root,
            )
            description = _clean_text(
                next(
                    (element.text or "" for element in channel if _xml_name(element.tag) == "description"),
                    "",
                )
            )[:1200]
            episodes = []
            items = [
                element for element in channel.iter()
                if _xml_name(element.tag) == "item"
            ][:100]
            for item in items:
                enclosure = next(
                    (element for element in item if _xml_name(element.tag) == "enclosure"),
                    None,
                )
                title = next(
                    (element.text or "" for element in item if _xml_name(element.tag) == "title"),
                    "Untitled episode",
                )
                published = next(
                    (element.text or "" for element in item if _xml_name(element.tag) in {"pubDate", "published"}),
                    "",
                )
                raw_description = next(
                    (element.text or "" for element in item if _xml_name(element.tag) in {"description", "summary"}),
                    "",
                )
                episodes.append({
                    "title": _clean_text(title),
                    "published": _clean_text(published),
                    "description": _clean_text(raw_description),
                    "audio_url": enclosure.get("url", "") if enclosure is not None else "",
                })
            self.after(0, self._show_episodes, episodes, description)
        except (OSError, ET.ParseError, ValueError) as error:
            self.after(0, self._show_episodes, [], f"Could not load episodes: {error}")

    def _show_episodes(self, episodes, description):
        if not self.winfo_exists():
            return
        self.description.configure(text=description or "No description available.")
        self._episodes = episodes
        self._episode_index = 0
        for child in self.episode_list.winfo_children():
            child.destroy()
        if not episodes:
            ctk.CTkLabel(self.episode_list, text=description).pack(padx=16, pady=16)
            return
        self._render_episode_batch()

    def _render_episode_batch(self):
        if not self.winfo_exists():
            return
        end = min(self._episode_index + 10, len(self._episodes))
        for episode in self._episodes[self._episode_index:end]:
            card = ctk.CTkFrame(
                self.episode_list, fg_color=("#f5f5f5", "#2a2a2a"),
                border_width=1, border_color=("#d0d0d0", "#555555"), corner_radius=10,
            )
            card.pack(fill="x", padx=8, pady=4)
            ctk.CTkLabel(
                card, text=episode["title"], anchor="w", justify="left",
                font=ctk.CTkFont(size=14, weight="bold"),
            ).pack(fill="x", padx=10, pady=(10, 2))
            ctk.CTkLabel(
                card, text=episode["published"], anchor="w",
            ).pack(fill="x", padx=10, pady=(0, 4))
            ctk.CTkLabel(
                card,                 text=episode["description"][:600], anchor="w", justify="left",
                wraplength=900,
            ).pack(fill="x", padx=10, pady=(0, 10))
        self._episode_index = end
        if self._episode_index < len(self._episodes):
            self.after(50, self._render_episode_batch)


def _clean_text(value):
    text = re.sub(r"<[^>]+>", " ", value or "")
    return re.sub(r"\s+", " ", unescape(text)).strip()


def _xml_name(tag):
    return tag.rsplit("}", 1)[-1].lower() if isinstance(tag, str) else ""


class SearchTab(ctk.CTkFrame):
    def __init__(self, master):
        super().__init__(master, fg_color="transparent")
        self._countries = ("us", "gb", "ca", "au", "de", "fr", "jp")
        self._country_index = 0
        self._loading = False
        self._seen_ids = set()
        self._album = None

        self.search_var = ctk.StringVar()
        self.search_entry = ctk.CTkEntry(
            self,
            textvariable=self.search_var,
            placeholder_text="Search podcasts...",
            height=40,
        )
        self.search_entry.pack(fill="x", padx=24, pady=(24, 8))

        self.search_button = ctk.CTkButton(
            self,
            text="Search",
            command=self.search,
            height=40,
        )
        self.search_button.pack(anchor="e", padx=24, pady=(0, 16))

        self.status = ctk.CTkLabel(
            self,
            text="Popular on Apple Podcasts",
            anchor="w",
        )
        self.status.pack(fill="x", padx=24, pady=(0, 8))

        self.podcast_list = ctk.CTkScrollableFrame(self, fg_color=("white", "#181818"))
        self.podcast_list.pack(fill="both", expand=True, padx=24, pady=(0, 24))
        self.podcast_list._parent_canvas.bind(
            "<Configure>", lambda _event: self._check_scroll()
        )
        self.podcast_list._parent_canvas.bind(
            "<MouseWheel>", lambda _event: self.after(100, self._check_scroll)
        )
        self.podcast_list._parent_canvas.bind(
            "<Button-4>", lambda _event: self.after(100, self._check_scroll)
        )
        self.podcast_list._parent_canvas.bind(
            "<Button-5>", lambda _event: self.after(100, self._check_scroll)
        )

        self.search_entry.bind("<Return>", lambda _event: self.search())
        self.after(100, self.load_more_popular)

    def search(self):
        query = self.search_var.get().strip()
        if query:
            self._seen_ids.clear()
            self._clear_results()
            self.status.configure(text=f'Searching Apple Podcasts for "{query}"...')
            threading.Thread(target=self._search_podcasts, args=(query,), daemon=True).start()
        else:
            self.status.configure(text="Popular on Apple Podcasts")

    def _search_podcasts(self, query):
        try:
            params = urllib.parse.urlencode({
                "term": query, "media": "podcast", "entity": "podcast",
                "country": "US", "limit": 50,
            })
            request = urllib.request.Request(
                f"https://itunes.apple.com/search?{params}",
                headers={"User-Agent": "StreamAngel/1.0"},
            )
            with urllib.request.urlopen(request, timeout=15) as response:
                results = json.load(response).get("results", [])
            self.after(0, self._append_popular, results)
        except (OSError, ValueError, TypeError) as error:
            self.after(0, self._show_popular_error, error)

    def _clear_results(self):
        for child in self.podcast_list.winfo_children():
            child.destroy()

    def open_album(self, podcast):
        if self._album is not None:
            self._album.destroy()
        self.search_entry.pack_forget()
        self.search_button.pack_forget()
        self.status.pack_forget()
        self.podcast_list.pack_forget()
        self._album = PodcastAlbum(self, podcast, self.close_album)
        self._album.pack(fill="both", expand=True)

    def close_album(self):
        if self._album is not None:
            self._album.destroy()
            self._album = None
        self.search_entry.pack(fill="x", padx=24, pady=(24, 8))
        self.search_button.pack(anchor="e", padx=24, pady=(0, 16))
        self.status.pack(fill="x", padx=24, pady=(0, 8))
        self.podcast_list.pack(fill="both", expand=True, padx=24, pady=(0, 24))

    def load_more_popular(self):
        if self._loading:
            return
        self._loading = True
        self.status.configure(text="Loading popular podcasts from Apple Podcasts...")
        country = self._countries[self._country_index % len(self._countries)]
        self._country_index += 1
        url = f"https://rss.applemarketingtools.com/api/v2/{country}/podcasts/top/100/podcasts.json"
        threading.Thread(
            target=self._fetch_popular,
            args=(url,),
            daemon=True,
        ).start()

    def _fetch_popular(self, url):
        try:
            request = urllib.request.Request(
                url,
                headers={"User-Agent": "StreamAngel/1.0"},
            )
            with urllib.request.urlopen(request, timeout=15) as response:
                payload = json.load(response)
            podcasts = payload.get("feed", {}).get("results", [])
            self.after(0, self._append_popular, podcasts)
        except (OSError, ValueError, TypeError) as error:
            self.after(0, self._show_popular_error, error)

    def _append_popular(self, podcasts):
        added = 0
        for podcast in podcasts:
            podcast_id = podcast.get("id") or podcast.get("name")
            if not podcast_id or podcast_id in self._seen_ids:
                continue
            podcast.setdefault("id", podcast.get("collectionId", podcast_id))
            podcast.setdefault("name", podcast.get("collectionName", "Untitled podcast"))
            podcast.setdefault("artistName", podcast.get("artist_name", "Unknown creator"))
            podcast.setdefault("artworkUrl100", podcast.get("artworkUrl600", ""))
            self._seen_ids.add(podcast_id)
            PodcastCard(
                self.podcast_list, podcast, self.open_album, self.library_changed
            ).pack(
                fill="x", padx=12, pady=6
            )
            added += 1
        self._loading = False
        self.status.configure(text=f"Popular on Apple Podcasts ({len(self._seen_ids)})")
        if not added:
            self.load_more_popular()

    def _show_popular_error(self, error):
        self._loading = False
        self.status.configure(text=f"Could not load popular podcasts: {error}")

    def _check_scroll(self):
        _, bottom = self.podcast_list._parent_canvas.yview()
        if bottom >= 0.9:
            self.load_more_popular()

    def library_changed(self):
        self.master.master.library_tab.refresh()


class LibraryTab(ctk.CTkFrame):
    def __init__(self, master, open_album):
        super().__init__(master, fg_color="transparent")
        self.open_album = open_album
        ctk.CTkLabel(
            self,
            text="Your library",
            font=ctk.CTkFont(size=20, weight="bold"),
            anchor="w",
        ).pack(fill="x", padx=24, pady=(24, 8))
        self.podcast_list = ctk.CTkScrollableFrame(
            self, fg_color=("white", "#181818")
        )
        self.podcast_list.pack(fill="both", expand=True, padx=24, pady=(0, 24))
        self.refresh()

    def refresh(self):
        for child in self.podcast_list.winfo_children():
            child.destroy()
        library = load_library()
        if not library:
            ctk.CTkLabel(
                self.podcast_list,
                text="Save a podcast from Search to add it to your library.",
                anchor="w",
            ).pack(fill="x", padx=12, pady=12)
            return
        for podcast in library:
            PodcastCard(
                self.podcast_list, podcast, self.open_album, self.refresh
            ).pack(fill="x", padx=12, pady=6)


class SettingsTab(ctk.CTkFrame):
    def __init__(self, master, appearance_command):
        super().__init__(master, fg_color="transparent")
        ctk.CTkLabel(
            self,
            text="Settings",
            font=ctk.CTkFont(size=20, weight="bold"),
            anchor="w",
        ).pack(fill="x", padx=24, pady=(24, 16))

        appearance = ctk.CTkOptionMenu(
            self,
            values=["System", "Dark", "Light"],
            command=appearance_command,
        )
        appearance.set("Dark")
        appearance.pack(anchor="w", padx=24, pady=8)


class App(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("StreamAngel")
        self.attributes("-fullscreen", True)
        self.configure(fg_color=("#f2f2f2", "#111111"))

        top_bar = ctk.CTkFrame(
            self,
            fg_color=("#ffffff", "#1e1e1e"),
            corner_radius=16,
            border_width=1,
            border_color=("#d0d0d0", "#333333"),
        )
        top_bar.pack(fill="x", padx=16, pady=16)
        top_bar.grid_columnconfigure(3, weight=1)

        content = ctk.CTkFrame(self, fg_color="transparent")
        content.pack(fill="both", expand=True, padx=16, pady=(0, 16))

        pages = {}

        def show_page(name):
            for page in pages.values():
                page.pack_forget()
            pages[name].pack(fill="both", expand=True)

        for column, tab_name in enumerate(("Search", "Library", "Settings")):
            ctk.CTkButton(
                top_bar,
                text=tab_name,
                command=lambda name=tab_name: show_page(name),
                width=150,
                height=40,
                fg_color=("#2563eb", "#2563eb"),
                hover_color=("#1d4ed8", "#1d4ed8"),
            ).grid(
                row=0,
                column=column,
                padx=(10 if column == 0 else 0, 0),
                pady=8,
                sticky="w",
            )

        self.search_tab = SearchTab(content)
        self.library_tab = LibraryTab(content, self.search_tab.open_album)
        self.settings_tab = SettingsTab(content, self.change_appearance)
        pages.update(
            Search=self.search_tab,
            Library=self.library_tab,
            Settings=self.settings_tab,
        )
        show_page("Search")

        ctk.CTkButton(
            top_bar,
            text="Quit",
            command=self.destroy,
            width=100,
            height=40,
            fg_color=("#c0392b", "#a53223"),
            hover_color=("#962d22", "#7f281d"),
        ).grid(row=0, column=4, padx=(5, 10), pady=8)

    def change_appearance(self, mode):
        ctk.set_appearance_mode(mode)
        self.update_idletasks()


if __name__ == "__main__":
    app = App()
    app.mainloop()
