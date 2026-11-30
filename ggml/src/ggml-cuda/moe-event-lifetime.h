#pragma once

// Long-lived MoE cache events can outlive the backend context and streams that recorded them.
// An event handle can retain a runtime-internal reference to its recording stream even after the
// event completed, so it must be synchronized and destroyed before that stream is destroyed.
// Track the last recording stream and retire the event when that stream goes away.

template <typename Event, typename Ops>
struct moe_stream_event {
    Event        ev            = nullptr;
    const void * record_stream = nullptr;
    bool         recorded      = false;

    bool ensure() {
        if (ev != nullptr) {
            return true;
        }
        ev = Ops::create();
        record_stream = nullptr;
        recorded = false;
        return ev != nullptr;
    }

    bool record(void * stream) {
        if (ev == nullptr || !Ops::record(ev, stream)) {
            return false;
        }
        record_stream = stream;
        recorded = true;
        return true;
    }

    bool query() const {
        return ev != nullptr && Ops::query(ev);
    }

    bool owns(const void * stream) const {
        return ev != nullptr && recorded && stream != nullptr && record_stream == stream;
    }

    // A stream is about to be destroyed: finish the event work, then drop the handle.
    bool retire(const void * stream) {
        if (!owns(stream)) {
            return false;
        }
        if (recorded) {
            Ops::sync(ev);
        }
        Ops::destroy(ev);
        ev = nullptr;
        record_stream = nullptr;
        recorded = false;
        return true;
    }

    // Synchronous teardown for table or pool free sites that own the event outright.
    bool destroy_now() {
        if (ev == nullptr) {
            return false;
        }
        if (recorded) {
            Ops::sync(ev);
        }
        Ops::destroy(ev);
        ev = nullptr;
        record_stream = nullptr;
        recorded = false;
        return true;
    }
};
