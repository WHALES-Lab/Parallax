var BorrowedSurfaceZoteroBridge = {
  observerID: "borrowed-surface-zotero-bridge",
  timer: null,
  lastSelectionKey: "",
  lastSelectionAt: 0,
  lastReaderKey: "",
  lastReaderInfo: null,
  eventsPath: __BRIDGE_EVENTS_PATH__,
  importRequestsPath: __BRIDGE_IMPORT_REQUESTS_PATH__,
  processedImportRequests: {},
  pendingCollectionRequests: {},
  reviewPaperIDByParentItemID: {},
  importRequestPolling: false,

  startup: async function () {
    try {
      // The installer enables profile scanning only for first discovery.
      // Restore Zotero's default once this specific bridge is running.
      Services.prefs.clearUserPref("extensions.startupScanScopes");
    } catch (error) {}
    this.loadProcessedImportRequests();
    this.log({ type: "bridge_started", zoteroVersion: this.safeGet(function () { return Zotero.version; }) });
    this.registerNotifier();
    await this.pollImportRequests();
    this.timer = setInterval(() => {
      this.poll();
      this.pollImportRequests();
    }, 1000);
    this.poll();
  },

  shutdown: function () {
    this.flushSelectionDwell();
    if (this.lastReaderKey) {
      this.log({
        type: "reader_closed",
        item: this.lastReaderInfo || { key: this.lastReaderKey },
        reason: "zotero_shutdown"
      });
      this.lastReaderKey = "";
      this.lastReaderInfo = null;
    }
    if (this.timer) {
      clearInterval(this.timer);
      this.timer = null;
    }
    try {
      if (typeof Zotero !== "undefined" && Zotero.Notifier) {
        Zotero.Notifier.unregisterObserver(this.observerID);
      }
    } catch (error) {}
    this.log({ type: "bridge_stopped" });
  },

  registerNotifier: function () {
    try {
      const observer = {
        notify: (event, type, ids, extraData) => {
          this.log({
            type: "zotero_notifier",
            action: event,
            objectType: type,
            ids: Array.isArray(ids) ? ids : [],
            extraKeys: extraData ? Object.keys(extraData) : []
          });
          if (type === "item" && ["add", "modify"].includes(String(event || ""))) {
            this.captureNotifierItems(event, Array.isArray(ids) ? ids : []);
          }
        }
      };
      Zotero.Notifier.registerObserver(observer, ["item", "collection", "tab"], this.observerID);
    } catch (error) {
      this.log({ type: "bridge_warning", message: "Could not register Zotero notifier", error: String(error) });
    }
  },

  captureNotifierItems: async function (action, ids) {
    for (const value of ids) {
      try {
        const itemID = Number(value);
        const item = itemID && Zotero.Items && typeof Zotero.Items.getAsync === "function"
          ? await Zotero.Items.getAsync(itemID)
          : itemID && Zotero.Items
          ? Zotero.Items.get(itemID)
          : null;
        if (!item || typeof item.isAnnotation !== "function" || !item.isAnnotation()) {
          continue;
        }
        if (typeof item.loadDataType === "function") {
          await item.loadDataType("annotation");
          await item.loadDataType("annotationDeferred");
        }
        const attachmentID = Number(item.parentID || item.parentItemID || 0);
        const attachment = attachmentID && Zotero.Items && typeof Zotero.Items.getAsync === "function"
          ? await Zotero.Items.getAsync(attachmentID)
          : attachmentID && Zotero.Items
          ? Zotero.Items.get(attachmentID)
          : null;
        const parentItemID = Number(
          attachment && (attachment.parentID || attachment.parentItemID) || attachmentID || 0
        );
        const parentItem = parentItemID && Zotero.Items && typeof Zotero.Items.getAsync === "function"
          ? await Zotero.Items.getAsync(parentItemID)
          : parentItemID && Zotero.Items
          ? Zotero.Items.get(parentItemID)
          : null;
        const parentDescription = parentItem ? this.describeItem(parentItem) : {};
        this.log({
          type: "annotation_saved",
          action: String(action || "modify"),
          annotation: {
            source: "zotero_live_bridge",
            paper_id: String(this.reviewPaperIDByParentItemID[String(parentItemID)] || ""),
            zotero_annotation_item_id: item.id || "",
            zotero_attachment_item_id: attachmentID || "",
            zotero_parent_item_id: parentItemID || "",
            zotero_annotation_key: item.key || "",
            type: item.annotationType || "annotation",
            annotation_type: item.annotationType || "annotation",
            page: item.annotationPageLabel || "",
            text: item.annotationText || "",
            comment: item.annotationComment || "",
            quoted_text: item.annotationText || "",
            user_comment: item.annotationComment || "",
            color: item.annotationColor || "",
            author_name: item.annotationAuthorName || "",
            sort_index: item.annotationSortIndex || "",
            position: item.annotationPosition || "",
            zotero_parent_title: parentDescription.title || "",
            zotero_parent_doi: parentDescription.DOI || "",
            zotero_parent_url: parentDescription.url || ""
          }
        });
      } catch (error) {
        this.log({
          type: "bridge_warning",
          message: "Could not capture a saved Zotero annotation",
          item_id: value,
          error: String(error)
        });
      }
    }
  },

  poll: function () {
    this.pollSelection();
    this.pollReader();
  },

  pollSelection: function () {
    let item = null;
    try {
      const pane = Zotero.getActiveZoteroPane && Zotero.getActiveZoteroPane();
      if (!pane) return;
      let selected = [];
      if (typeof pane.getSelectedItems === "function") {
        selected = pane.getSelectedItems();
      } else if (pane.itemsView && typeof pane.itemsView.getSelectedItems === "function") {
        selected = pane.itemsView.getSelectedItems();
      }
      item = selected && selected.length ? selected[0] : null;
    } catch (error) {
      return;
    }
    const key = item ? this.itemKey(item) : "";
    if (key === this.lastSelectionKey) return;
    this.flushSelectionDwell();
    this.lastSelectionKey = key;
    this.lastSelectionAt = Date.now();
    if (item) {
      this.log({ type: "selection_changed", item: this.describeItem(item) });
    }
  },

  pollReader: function () {
    let readerInfo = null;
    try {
      readerInfo = this.activeReaderInfo();
    } catch (error) {
      readerInfo = null;
    }
    const key = readerInfo ? String(readerInfo.key || readerInfo.itemID || "") : "";
    if (key === this.lastReaderKey) return;
    const previousKey = this.lastReaderKey;
    const previousInfo = this.lastReaderInfo;
    if (previousKey) {
      this.log({
        type: "reader_closed",
        item: previousInfo || { key: previousKey },
        reason: key ? "reader_switched" : "reader_closed"
      });
    }
    if (previousKey && key) {
      this.log({
        type: "reader_switched",
        fromItem: previousInfo || { key: previousKey },
        toItem: readerInfo
      });
    }
    this.lastReaderKey = key;
    this.lastReaderInfo = readerInfo;
    if (key) {
      this.log({ type: "reader_opened", item: readerInfo });
    }
  },

  activeReaderInfo: function () {
    try {
      if (typeof Zotero_Tabs !== "undefined") {
        const selectedID = Zotero_Tabs.selectedID || Zotero_Tabs._selectedID;
        const tabs = Zotero_Tabs._tabs || Zotero_Tabs.tabs || [];
        const tabList = Array.isArray(tabs) ? tabs : Object.values(tabs);
        for (const tab of tabList) {
          if (!tab) continue;
          const selected = tab.id === selectedID || tab.tabID === selectedID || tab.selected;
          const type = String(tab.type || tab.tabType || "");
          if (selected && type.toLowerCase().includes("reader")) {
            const itemID = tab.data && (tab.data.itemID || tab.data.parentItemID);
            const item = itemID && Zotero.Items ? Zotero.Items.get(itemID) : null;
            return item ? this.describeItem(item) : { itemID: itemID || "", title: tab.title || "", type: type };
          }
        }
      }
    } catch (error) {}
    try {
      if (Zotero.Reader && Zotero.Reader._readers) {
        const readers = Object.values(Zotero.Reader._readers);
        for (const reader of readers) {
          if (!reader) continue;
          const itemID = reader.itemID || reader._itemID;
          const item = itemID && Zotero.Items ? Zotero.Items.get(itemID) : null;
          if (item) return this.describeItem(item);
        }
      }
    } catch (error) {}
    return null;
  },

  flushSelectionDwell: function () {
    if (!this.lastSelectionKey || !this.lastSelectionAt) return;
    const duration = Math.max(0, (Date.now() - this.lastSelectionAt) / 1000);
    if (duration >= 2) {
      this.log({ type: "selection_dwell", itemKey: this.lastSelectionKey, duration_seconds: Math.round(duration * 10) / 10 });
    }
  },

  describeItem: function (item) {
    const getField = (field) => {
      try {
        if (item && typeof item.getField === "function") return item.getField(field) || "";
      } catch (error) {}
      return "";
    };
    let parentID = "";
    try {
      parentID = item.parentID || (typeof item.parentItemID !== "undefined" ? item.parentItemID : "");
    } catch (error) {}
    return {
      itemID: this.safeGet(function () { return item.id; }) || "",
      key: this.safeGet(function () { return item.key; }) || "",
      itemType: this.safeGet(function () { return item.itemType; }) || "",
      title: getField("title"),
      DOI: getField("DOI"),
      url: getField("url"),
      parentItemID: parentID
    };
  },

  itemKey: function (item) {
    const desc = this.describeItem(item);
    return String(desc.key || desc.itemID || "");
  },

  pollImportRequests: async function () {
    if (this.importRequestPolling) return;
    this.importRequestPolling = true;
    let lines = [];
    try {
      const file = this.localFile(this.importRequestsPath);
      if (!file.exists()) return;
      lines = this.readFile(file).split(/\r?\n/).filter(Boolean);
    } catch (error) {
      return;
    } finally {
      if (!lines.length) this.importRequestPolling = false;
    }
    let collectionToSelect = "";
    try {
      for (const line of lines) {
        let request = null;
        try {
          request = JSON.parse(line);
        } catch (error) {
          continue;
        }
        const requestID = request.request_id || request.timestamp || line;
        if (this.processedImportRequests[requestID]) continue;
        let completed = true;
        if (request.type === "import_pdf") {
          completed = await this.importPDFRequest(request);
        } else if (request.type === "add_items_to_collection") {
          completed = await this.addItemsToCollectionRequest(request);
        }
        if (completed) {
          this.processedImportRequests[requestID] = true;
          if (request.collection_name) {
            collectionToSelect = String(request.collection_name).trim();
          }
        }
      }
    } finally {
      this.importRequestPolling = false;
    }
    // Selecting the destination collection while every individual PDF is still
    // being imported makes Zotero rebuild the item tree repeatedly. On larger
    // batches that can leave the pane stuck at "Loading items…". Select once,
    // after the whole request batch has settled.
    if (collectionToSelect) {
      try {
        if (Zotero.Promise && typeof Zotero.Promise.delay === "function") {
          await Zotero.Promise.delay(150);
        }
        const libraryID = Zotero.Libraries && Zotero.Libraries.userLibraryID;
        const collections = libraryID ? await Zotero.Collections.getByLibrary(libraryID) : [];
        const normalizedName = collectionToSelect.toLowerCase();
        const collection = (collections || []).find((candidate) => {
          return candidate && String(candidate.name || "").trim().toLowerCase() === normalizedName;
        });
        if (collection) {
          await this.selectCollectionInPane(collection);
        } else {
          this.log({
            type: "collection_view_error",
            collection_name: collectionToSelect,
            error: "imported collection was not found after batch completion"
          });
        }
      } catch (error) {
        this.log({
          type: "bridge_warning",
          message: "Could not select imported collection after batch completion",
          collection_name: collectionToSelect,
          error: String(error)
        });
      }
    }
  },

  loadProcessedImportRequests: function () {
    try {
      const file = this.localFile(this.eventsPath);
      if (!file.exists()) return;
      const terminalTypes = {
        import_pdf_ok: true,
        import_pdf_error: true,
        collection_membership_ok: true,
        collection_membership_error: true
      };
      for (const line of this.readFile(file).split(/\r?\n/).filter(Boolean)) {
        try {
          const event = JSON.parse(line);
          if (terminalTypes[event.type] && event.request_id) {
            this.processedImportRequests[event.request_id] = true;
          }
        } catch (error) {}
      }
    } catch (error) {}
  },

  ensureCollection: async function (collectionName) {
    const libraryID = Zotero.Libraries && Zotero.Libraries.userLibraryID;
    const normalizedName = String(collectionName || "").trim();
    if (!libraryID || !normalizedName) return null;
    const collections = await Zotero.Collections.getByLibrary(libraryID);
    let collection = (collections || []).find((candidate) => {
      return candidate && String(candidate.name || "").trim().toLowerCase() === normalizedName.toLowerCase();
    });
    if (!collection && typeof Zotero.Collection === "function") {
      collection = new Zotero.Collection();
      collection.libraryID = libraryID;
      collection.name = normalizedName;
      await collection.saveTx();
      this.log({
        type: "collection_created",
        collection_name: normalizedName,
        collection_id: collection.id || ""
      });
    }
    return collection;
  },

  selectCollectionInPane: async function (collection) {
    if (!collection || !collection.id) return false;
    try {
      const pane = Zotero.getActiveZoteroPane && Zotero.getActiveZoteroPane();
      const view = pane && pane.collectionsView;
      if (!view || typeof view.selectCollection !== "function") {
        throw new Error("active Zotero collection tree is unavailable");
      }
      const delay = async (milliseconds) => {
        if (Zotero.Promise && typeof Zotero.Promise.delay === "function") {
          await Zotero.Promise.delay(milliseconds);
        }
      };
      const rowID = "C" + collection.id;
      let rowReady = false;
      for (let attempt = 0; attempt < 50; attempt++) {
        const rowIndex = typeof view.getRowIndexByID === "function"
          ? view.getRowIndexByID(rowID)
          : false;
        const selectionSuppressed = Boolean(
          view.selection && view.selection.selectEventsSuppressed
        );
        if (rowIndex !== false && rowIndex !== undefined && !selectionSuppressed) {
          rowReady = true;
          break;
        }
        await delay(100);
      }
      if (!rowReady) {
        throw new Error("imported collection row did not become selectable");
      }
      const selected = await view.selectCollection(collection.id);
      if (selected === false) {
        throw new Error("imported collection could not be selected");
      }
      const itemView = (pane && pane.itemsView) || view.itemTreeView;
      if (!itemView) {
        throw new Error("active Zotero item tree is unavailable");
      }
      let selectedRowReady = false;
      for (let attempt = 0; attempt < 50; attempt++) {
        const selectedRows = Array.isArray(itemView.collectionTreeRows)
          ? itemView.collectionTreeRows
          : itemView.collectionTreeRow
          ? [itemView.collectionTreeRow]
          : [];
        let selectedCollections = [];
        try {
          selectedCollections = pane && typeof pane.getSelectedCollections === "function"
            ? pane.getSelectedCollections() || []
            : [];
        } catch (error) {}
        const matchingRow = selectedRows.some((row) => {
          return row && String(row.id || "") === rowID;
        });
        const matchingCollection = selectedCollections.some((candidate) => {
          return candidate && Number(candidate.id || 0) === Number(collection.id);
        });
        if (matchingRow || matchingCollection) {
          selectedRowReady = true;
          break;
        }
        await delay(100);
      }
      if (!selectedRowReady) {
        throw new Error("item tree did not bind to the imported collection");
      }
      let childItems = [];
      if (typeof collection.getChildItems === "function") {
        childItems = await collection.getChildItems();
      }
      const expectedItems = (childItems || []).filter((item) => item && !item.deleted).length;
      let visibleItems = Number(itemView.rowCount || 0);
      let loadTimedOut = false;
      let repairAttempts = 0;
      const settleWithin = async (operation, milliseconds) => {
        const guarded = Promise.resolve(operation).catch(function () { return false; });
        if (!(Zotero.Promise && typeof Zotero.Promise.delay === "function")) {
          return guarded;
        }
        let timedOut = false;
        const result = await Promise.race([
          guarded,
          Zotero.Promise.delay(milliseconds).then(function () {
            timedOut = true;
            return false;
          })
        ]);
        return { result: result, timedOut: timedOut };
      };
      const waitForItemTree = async (milliseconds) => {
        loadTimedOut = false;
        if (typeof itemView.waitForLoad !== "function") return;
        const settled = await settleWithin(itemView.waitForLoad(), milliseconds);
        loadTimedOut = Boolean(settled && settled.timedOut);
      };
      await waitForItemTree(2500);
      visibleItems = Number(itemView.rowCount || 0);
      // Zotero 10 can leave the item tree's loading message active when a new
      // collection is selected immediately after a batch of indexed imports.
      // Refresh the already-bound item tree first, then reselect as a fallback.
      for (
        let attempt = 0;
        expectedItems && visibleItems < expectedItems && attempt < 4;
        attempt++
      ) {
        repairAttempts = attempt + 1;
        try {
          if (
            attempt === 0
            && typeof itemView.refreshAndMaintainSelection === "function"
          ) {
            await settleWithin(itemView.refreshAndMaintainSelection(), 2000);
          } else {
            await settleWithin(view.selectLibrary(collection.libraryID), 1500);
            await delay(100);
            await settleWithin(view.selectCollection(collection.id), 1500);
          }
        } catch (error) {
          try {
            await settleWithin(view.selectLibrary(collection.libraryID), 1500);
            await delay(100);
            await settleWithin(view.selectCollection(collection.id), 1500);
          } catch (selectionError) {}
        }
        await waitForItemTree(1200);
        visibleItems = Number(itemView.rowCount || 0);
        if (visibleItems >= expectedItems) break;
        await delay(Math.min(1000, 250 + attempt * 150));
      }
      if (loadTimedOut && visibleItems < expectedItems) {
        throw new Error(
          "item tree load timed out after collection-view refresh: "
          + visibleItems + "/" + expectedItems
        );
      }
      if (expectedItems && visibleItems < expectedItems) {
        throw new Error(
          "item tree loaded fewer rows than the imported collection: "
          + visibleItems + "/" + expectedItems
        );
      }
      this.log({
        type: "collection_view_ready",
        collection_name: String(collection.name || ""),
        collection_id: collection.id,
        visible_items: visibleItems,
        expected_items: expectedItems,
        repair_attempts: repairAttempts
      });
      return true;
    } catch (error) {
      this.log({
        type: "collection_view_error",
        collection_name: String(collection.name || ""),
        collection_id: collection.id || "",
        error: String(error)
      });
      return false;
    }
  },

  addItemsToCollectionRequest: async function (request) {
    try {
      const libraryID = Zotero.Libraries && Zotero.Libraries.userLibraryID;
      const collectionName = String(request.collection_name || "").trim();
      if (!libraryID || !collectionName) {
        this.log({
          type: "collection_membership_error",
          request_id: request.request_id,
          collection_name: collectionName,
          error: "missing library or collection name"
        });
        return true;
      }
      const collections = await Zotero.Collections.getByLibrary(libraryID);
      let collection = (collections || []).find((candidate) => {
        return candidate && String(candidate.name || "").trim().toLowerCase() === collectionName.toLowerCase();
      });
      if (!collection && request.create_if_missing && typeof Zotero.Collection === "function") {
        collection = new Zotero.Collection();
        collection.libraryID = libraryID;
        collection.name = collectionName;
        await collection.saveTx();
        this.log({
          type: "collection_created",
          request_id: request.request_id,
          collection_name: collectionName,
          collection_id: collection.id || ""
        });
      }
      if (!collection) {
        // A manual BibTeX import creates the destination collection asynchronously.
        return false;
      }
      // Collection and item relationship data are lazy-loaded in Zotero. Calling
      // collection.addItems() with cached library items before their `collections`
      // data is loaded raises UnloadedDataException and silently leaves reused
      // papers outside the new collection.
      if (typeof collection.loadDataType === "function") {
        await collection.loadDataType("childItems");
      }
      const minimumItems = Math.max(0, Number(request.minimum_collection_items || 0));
      const settleMilliseconds = Math.max(0, Number(request.settle_seconds || 0) * 1000);
      if (minimumItems || settleMilliseconds) {
        let childItems = [];
        try {
          childItems = typeof collection.getChildItems === "function"
            ? await collection.getChildItems()
            : [];
        } catch (error) {
          return false;
        }
        const childIDs = (childItems || [])
          .filter((item) => item && !item.deleted)
          .map((item) => Number(item.id || 0))
          .filter(Boolean)
          .sort((left, right) => left - right);
        if (childIDs.length < minimumItems) {
          delete this.pendingCollectionRequests[request.request_id];
          return false;
        }
        const signature = childIDs.join(",");
        const prior = this.pendingCollectionRequests[request.request_id];
        if (!prior || prior.signature !== signature) {
          this.pendingCollectionRequests[request.request_id] = {
            signature: signature,
            stableSince: Date.now()
          };
          return false;
        }
        if (Date.now() - prior.stableSince < settleMilliseconds) return false;
        delete this.pendingCollectionRequests[request.request_id];
      }
      const itemIDs = [];
      const resolvedItems = [];
      for (const value of Array.isArray(request.item_ids) ? request.item_ids : []) {
        const itemID = Number(value);
        let item = null;
        try {
          item = itemID && Zotero.Items && typeof Zotero.Items.getAsync === "function"
            ? await Zotero.Items.getAsync(itemID)
            : itemID && Zotero.Items
            ? Zotero.Items.get(itemID)
            : null;
        } catch (error) {}
        if (item && !item.deleted && item.libraryID === libraryID) {
          itemIDs.push(item.id);
          resolvedItems.push(item);
        }
      }
      for (const key of Array.isArray(request.item_keys) ? request.item_keys : []) {
        let item = null;
        try {
          item = Zotero.Items && typeof Zotero.Items.getByLibraryAndKeyAsync === "function"
            ? await Zotero.Items.getByLibraryAndKeyAsync(libraryID, String(key))
            : Zotero.Items && typeof Zotero.Items.getByLibraryAndKey === "function"
            ? Zotero.Items.getByLibraryAndKey(libraryID, String(key))
            : null;
        } catch (error) {}
        if (item && !item.deleted && !itemIDs.includes(item.id)) {
          itemIDs.push(item.id);
          resolvedItems.push(item);
        }
      }
      if (!itemIDs.length) {
        this.log({
          type: "collection_membership_error",
          request_id: request.request_id,
          collection_name: collectionName,
          paper_ids: request.paper_ids || [],
          error: "no matching Zotero items"
        });
        return true;
      }
      const items = resolvedItems;
      if (items.length && Zotero.Items && typeof Zotero.Items.loadDataTypes === "function") {
        await Zotero.Items.loadDataTypes(items, ["collections"]);
      } else {
        for (const item of items) {
          if (typeof item.loadDataType === "function") {
            await item.loadDataType("collections");
          }
        }
      }
      await Zotero.DB.executeTransaction(async () => {
        await collection.addItems(itemIDs);
      });
      this.log({
        type: "collection_membership_ok",
        request_id: request.request_id,
        collection_name: collectionName,
        collection_id: collection.id || "",
        item_ids: itemIDs,
        paper_ids: request.paper_ids || []
      });
      return true;
    } catch (error) {
      this.log({
        type: "collection_membership_error",
        request_id: request.request_id,
        collection_name: request.collection_name || "",
        paper_ids: request.paper_ids || [],
        error: String(error)
      });
      return true;
    }
  },

  importPDFRequest: async function (request) {
    try {
      const path = String(request.path || "");
      const file = this.localFile(path);
      if (!file.exists()) {
        this.log({
          type: "import_pdf_error",
          request_id: request.request_id,
          paper_id: request.paper_id || "",
          collection_name: request.collection_name || "",
          path: path,
          error: "file not found"
        });
        return true;
      }
      const libraryID = Zotero.Libraries && Zotero.Libraries.userLibraryID;
      const collection = await this.ensureCollection(request.collection_name);
      if (!collection) {
        this.log({
          type: "import_pdf_error",
          request_id: request.request_id,
          paper_id: request.paper_id || "",
          collection_name: request.collection_name || "",
          path: path,
          error: "collection could not be created"
        });
        return true;
      }
      let parentItem = null;
      const title = String(request.title || "").trim();
      if (title && typeof Zotero.Item === "function") {
        parentItem = new Zotero.Item(request.item_type || "journalArticle");
        parentItem.libraryID = libraryID;
        parentItem.setField("title", title);
        if (request.year) parentItem.setField("date", String(request.year));
        if (request.url) parentItem.setField("url", String(request.url));
        if (request.doi) parentItem.setField("DOI", String(request.doi));
        if (request.abstract) parentItem.setField("abstractNote", String(request.abstract));
        if (request.venue) {
          try {
            parentItem.setField(
              request.item_type === "conferencePaper" ? "proceedingsTitle" : "publicationTitle",
              String(request.venue)
            );
          } catch (error) {}
        }
        if (Array.isArray(request.authors)) {
          for (const author of request.authors.slice(0, 12)) {
            const name = String(author || "").trim();
            if (!name) continue;
            parentItem.setCreator(parentItem.numCreators(), {
              name,
              fieldMode: 1,
              creatorType: "author"
            });
          }
        }
        await parentItem.saveTx();
      }
      let item = null;
      if (Zotero.Attachments && typeof Zotero.Attachments.importFromFile === "function") {
        const options = { file, libraryID };
        if (parentItem) options.parentItemID = parentItem.id;
        item = await Zotero.Attachments.importFromFile(options);
      } else {
        this.log({
          type: "import_pdf_error",
          request_id: request.request_id,
          paper_id: request.paper_id || "",
          collection_name: request.collection_name || "",
          path: path,
          error: "Zotero.Attachments.importFromFile is unavailable"
        });
        return true;
      }
      const collectionItem = parentItem || item;
      if (collectionItem && collectionItem.id) {
        if (typeof collection.loadDataType === "function") {
          await collection.loadDataType("childItems");
        }
        if (typeof collectionItem.loadDataType === "function") {
          await collectionItem.loadDataType("collections");
        }
        await Zotero.DB.executeTransaction(async () => {
          await collection.addItems([collectionItem.id]);
        });
      }
      if (parentItem && parentItem.id && request.paper_id) {
        this.reviewPaperIDByParentItemID[String(parentItem.id)] = String(request.paper_id);
      }
      this.log({
        type: "import_pdf_ok",
        request_id: request.request_id,
        path: path,
        title: request.title || "",
        paper_id: request.paper_id || "",
        collection_name: request.collection_name || "",
        collection_id: collection.id || "",
        item: item ? this.describeItem(item) : {},
        parentItem: parentItem ? this.describeItem(parentItem) : {}
      });
      return true;
    } catch (error) {
      this.log({
        type: "import_pdf_error",
        request_id: request.request_id,
        paper_id: request.paper_id || "",
        collection_name: request.collection_name || "",
        path: request.path || "",
        error: String(error)
      });
      return true;
    }
  },

  log: function (event) {
    try {
      const payload = JSON.stringify(Object.assign({ timestamp: new Date().toISOString() }, event)) + "\n";
      const file = this.localFile(this.eventsPath);
      const parent = file.parent;
      if (parent && !parent.exists()) parent.create(Components.interfaces.nsIFile.DIRECTORY_TYPE, 0o755);
      const stream = Components.classes["@mozilla.org/network/file-output-stream;1"].createInstance(Components.interfaces.nsIFileOutputStream);
      stream.init(file, 0x02 | 0x08 | 0x10, 0o644, 0);
      const converter = Components.classes["@mozilla.org/intl/converter-output-stream;1"].createInstance(Components.interfaces.nsIConverterOutputStream);
      converter.init(stream, "UTF-8");
      converter.writeString(payload);
      converter.close();
    } catch (error) {}
  },

  readFile: function (file) {
    const stream = Components.classes["@mozilla.org/network/file-input-stream;1"].createInstance(Components.interfaces.nsIFileInputStream);
    stream.init(file, 0x01, 0o444, 0);
    const converter = Components.classes["@mozilla.org/intl/converter-input-stream;1"].createInstance(Components.interfaces.nsIConverterInputStream);
    converter.init(stream, "UTF-8", 0, 0);
    let output = "";
    const chunk = {};
    while (converter.readString(4096, chunk)) {
      output += chunk.value;
    }
    converter.close();
    return output;
  },

  localFile: function (path) {
    const file = Components.classes["@mozilla.org/file/local;1"].createInstance(Components.interfaces.nsIFile);
    file.initWithPath(path);
    return file;
  },

  safeGet: function (fn) {
    try {
      return fn();
    } catch (error) {
      return "";
    }
  }
};

function install(data, reason) {}

async function startup(data, reason) {
  await BorrowedSurfaceZoteroBridge.startup();
}

function shutdown(data, reason) {
  BorrowedSurfaceZoteroBridge.shutdown();
}

function uninstall(data, reason) {}
