#include "chat.h"

#include "chat-auto-parser-helpers.h"
#include "chat-auto-parser.h"
#include "chat-peg-parser.h"
#include "chat-tts-norm.h"
#include "common.h"
#include "ggml.h"
#include "json-schema-to-grammar.h"
#include "json.h"
#include "log.h"
#include "parsers/parsers.h"
#include "sampling.h"

#include "jinja/value.h"
#include "jinja/runtime.h"
#include "jinja/caps.h"
#include "peg-parser.h"

#include "hash/hash.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <deque>
#include <exception>
#include <functional>
#include <iomanip>
#include <map>

#include <optional>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using json = common_json;

static std::string format_time(const std::chrono::system_clock::time_point & now, const std::string & format) {
    auto               time       = std::chrono::system_clock::to_time_t(now);
    auto               local_time = *std::localtime(&time);
    std::ostringstream ss;
    ss << std::put_time(&local_time, format.c_str());
    auto res = ss.str();
    return res;
}

static json safe_args_parse(const std::string & to_parse) {
    std::string stripped = to_parse;
    if (to_parse.at(0) == '"' && to_parse.at(to_parse.length() - 1) == '"') {
        stripped = to_parse.substr(1, to_parse.length() - 1);
    }
    try {
        return json::parse(stripped);
    } catch (const common_json_error & e) {
        return stripped;
    }
}

static std::string string_diff(const std::string & last, const std::string & current) {
    if (last.empty()) {
        return current;
    }
    if (!string_starts_with(current, last)) {
        if (string_starts_with(last, current)) {
            // This happens if the last generation ended on a partial stop word (not erased),
            // and the current ended on a stop word (erased).
            return "";
        }
        throw std::runtime_error("Invalid diff: '" + last + "' not found at start of '" + current + "'");
    }
    return current.substr(last.size());
}

static bool has_content_or_tool_calls(const common_chat_msg & msg) {
    return !msg.content.empty() || !msg.tool_calls.empty();
}

std::string common_chat_msg::render_content(const std::string & delimiter) const {
    if (!content.empty() && !content_parts.empty()) {
        throw std::runtime_error("Cannot specify both content and content_parts");
    }
    if (!content.empty()) {
        return content;
    }

    std::string text;
    for (const auto & part : content_parts) {
        if (part.type == "text") {
            if (!text.empty()) {
                text += delimiter;
            }
            text += part.text;
        }
    }
    return text;
}

common_chat_role common_chat_role_from_string(const std::string & role) {
    if (role == "system")    { return COMMON_CHAT_ROLE_SYSTEM;    }
    if (role == "assistant") { return COMMON_CHAT_ROLE_ASSISTANT; }
    if (role == "user")      { return COMMON_CHAT_ROLE_USER;      }
    if (role == "tool")      { return COMMON_CHAT_ROLE_TOOL;      }
    return COMMON_CHAT_ROLE_UNKNOWN;
}

const char * common_chat_role_to_string(common_chat_role role) {
    switch (role) {
        case COMMON_CHAT_ROLE_SYSTEM:    return "system";
        case COMMON_CHAT_ROLE_ASSISTANT: return "assistant";
        case COMMON_CHAT_ROLE_USER:      return "user";
        case COMMON_CHAT_ROLE_TOOL:      return "tool";
        case COMMON_CHAT_ROLE_UNKNOWN:   return "";
    }
    return "";
}

void common_chat_msg_delimiters::tokenize(const llama_vocab * vocab) {
    for (auto & d : delimiters) {
        d.tokens = common_tokenize(vocab, d.delimiter, false, true);
    }
}

common_chat_msg_spans common_chat_msg_delimiters::split(const llama_tokens & tokens, const std::map<size_t, size_t> & skips) const {
    std::vector<std::pair<common_chat_role, size_t>> matches;

    auto skip = skips.begin();
    for (size_t i = 0; i < tokens.size();) {
        if (skip != skips.end() && i == skip->first) {
            i += skip->second;
            ++skip;
            continue;
        }
        for (const auto & d : delimiters) {
            if (i + d.tokens.size() > tokens.size()) {
                continue;
            }
            if (std::equal(d.tokens.begin(), d.tokens.end(), tokens.begin() + i)) {
                matches.emplace_back(d.role, i);
                break;
            }
        }
        i++;
    }

    matches.emplace_back(COMMON_CHAT_ROLE_UNKNOWN, tokens.size());

    common_chat_msg_spans spans;
    for (size_t i = 0; i + 1 < matches.size(); i++) {
        const auto & curr = matches[i];
        const auto & next = matches[i + 1];
        spans.add(curr.first, curr.second, next.second - curr.second);
    }

    return spans;
}

json common_chat_msg::to_json_oaicompat(bool concat_typed_text) const {
    if (!content.empty() && !content_parts.empty()) {
        throw std::runtime_error("Cannot specify both content and content_parts");
    }
    json jmsg {
        {"role", role},
    };
    if (!content.empty()) {
        jmsg["content"] = content;
    } else if (!content_parts.empty()) {
        if (concat_typed_text || contains_media()) {
            std::string text;
            bool last_was_media_marker = false;
            // join parts with newline, do not add newline before or after media markers
            for (const auto & part : content_parts) {
                bool add_new_line = true;
                if (part.type == "text") {
                    add_new_line = !last_was_media_marker && !text.empty();
                    last_was_media_marker = false;
                } else if (part.type == "media_marker") {
                    add_new_line = false;
                    last_was_media_marker = true;
                } else {
                    LOG_WRN("Ignoring content part type: %s\n", part.type.c_str());
                    continue;
                }

                if (add_new_line) {
                    text += '\n';
                }

                text += part.text;
            }
            jmsg["content"] = text;
        } else {
            auto & parts = jmsg["content"] = json::array();
            for (const auto & part : content_parts) {
                if (part.type == "tool_reference") {
                    parts.push_back({
                        {"type", part.type},
                        {"name", part.name},
                    });
                } else {
                    parts.push_back({
                        {"type", part.type},
                        {"text", part.text},
                    });
                }
            }
        }
    } else {
        jmsg["content"] = "";
    }
    if (!reasoning_content.empty()) {
        jmsg["reasoning_content"] = reasoning_content;
    }
    if (!tool_name.empty()) {
        jmsg["name"] = tool_name;
    }
    if (!tool_call_id.empty()) {
        jmsg["tool_call_id"] = tool_call_id;
    }
    if (!tool_calls.empty()) {
        jmsg["tool_calls"] = json::array();
        auto & jtool_calls = jmsg["tool_calls"];
        for (const auto & tool_call : tool_calls) {
            json tc {
                {"type", "function"},
                {"function", {
                    {"name", tool_call.name},
                    {"arguments", json(tool_call.arguments)},
                }},
            };
            if (!tool_call.id.empty()) {
                tc["id"] = tool_call.id;
            }
            // Some templates generate and require an id (sometimes in a very specific format, e.g. Mistral Nemo).
            // We only generate a random id for the ones that don't generate one by themselves
            // (they also won't get to see it as their template likely doesn't use it, so it's all for the client)
            // {"id", tc.id.empty() ? gen_tool_call_id() : tc.id},
            jtool_calls.push_back(tc);
        }
    }

    return jmsg;
}

std::vector<common_chat_msg_diff> common_chat_msg_diff::compute_diffs(const common_chat_msg & msg_prv,
                                                                      const common_chat_msg & msg_new) {
    std::vector<common_chat_msg_diff> diffs;
    if (msg_new.tool_calls.size() > msg_prv.tool_calls.size()) {
        diffs.reserve(msg_new.tool_calls.size() - msg_prv.tool_calls.size() + 3);
    } else {
        diffs.reserve(3);
    }

    // TODO: these can become expensive for long messages - how to optimize?
    if (msg_prv.reasoning_content != msg_new.reasoning_content) {
        auto & diff                  = diffs.emplace_back();
        diff.reasoning_content_delta = string_diff(msg_prv.reasoning_content, msg_new.reasoning_content);
    }
    if (msg_prv.content != msg_new.content) {
        auto & diff        = diffs.emplace_back();
        diff.content_delta = string_diff(msg_prv.content, msg_new.content);
    }

    if (msg_new.tool_calls.size() < msg_prv.tool_calls.size()) {
        std::string err = "Invalid diff: now finding less tool calls!\n";
        err += "  Previous (" + std::to_string(msg_prv.tool_calls.size()) + "):\n";
        for (const auto & tc : msg_prv.tool_calls) {
            err += "    - name: '" + tc.name + "', args: '" + tc.arguments + "'\n";
        }
        err += "  Current (" + std::to_string(msg_new.tool_calls.size()) + "):\n";
        for (const auto & tc : msg_new.tool_calls) {
            err += "    - name: '" + tc.name + "', args: '" + tc.arguments + "'\n";
        }
        err += "  Current msg text content:\n" + msg_new.content + "\n";
        throw std::runtime_error(err);
    }

    if (!msg_prv.tool_calls.empty()) {
        const auto   idx  = msg_prv.tool_calls.size() - 1;
        const auto & pref = msg_prv.tool_calls[idx];
        const auto & newf = msg_new.tool_calls[idx];
        // Allow tool name to change during incremental parsing:
        // - empty -> non-empty (initial discovery)
        // - prefix -> longer string (name grows as more input is parsed)
        if (pref.name != newf.name && !pref.name.empty() && !newf.name.empty()) {
            // Check if one is a prefix of the other (for incremental parsing where names grow or shrink)
            bool is_prefix = (newf.name.rfind(pref.name, 0) == 0);
            if (!is_prefix) {
                LOG_ERR("Tool call mismatch: prev='%s' new='%s'\n", pref.name.c_str(), newf.name.c_str());
                throw std::runtime_error("Invalid diff: tool call mismatch!");
            }
        }
        const auto args_diff = string_diff(pref.arguments, newf.arguments);
        if (!args_diff.empty() || pref.id != newf.id || pref.name != newf.name) {
            auto & diff          = diffs.emplace_back();
            diff.tool_call_index = idx;
            if (pref.id != newf.id || pref.name != newf.name) {
                diff.tool_call_delta.id   = newf.id;
                diff.tool_call_delta.name = newf.name;
            }
            diff.tool_call_delta.arguments = args_diff;
        }
    }
    for (size_t idx = msg_prv.tool_calls.size(); idx < msg_new.tool_calls.size(); ++idx) {
        auto & diff          = diffs.emplace_back();
        diff.tool_call_index = idx;
        diff.tool_call_delta = msg_new.tool_calls[idx];
    }

    return diffs;
}

using chat_template_caps = jinja::caps;

struct common_chat_templates {
    bool add_bos;
    bool add_eos;
    bool has_explicit_template;  // Model had builtin template or template overridden was specified.
    common_peg_tokens specials;
    std::unique_ptr<common_chat_template> template_default;  // always set (defaults to chatml)
    std::unique_ptr<common_chat_template> template_tool_use;
    std::unique_ptr<common_chat_template> template_tts;  // the prompt of a text to speak
    std::shared_ptr<common_tts_dicts> tts_dicts;         // dictionaries of the model for tts_dict(), by name
};

bool common_chat_tool_choice::allows(const std::string & name) const {
    return !is_none() && (allowed.empty() || std::find(allowed.begin(), allowed.end(), name) != allowed.end());
}

void common_chat_foreach_tool(const common_json & tools, const common_chat_tool_choice & tool_choice,
                              const std::function<void(size_t, const common_json &)> & fn) {
    for (size_t i = 0; i < tools.size(); i++) {
        const auto & tool = tools[i];
        if (tool_choice.allows(tool.at("function").at("name").get<std::string>())) {
            fn(i, tool);
        }
    }
}

common_chat_tool_choice common_chat_tool_choice_parse_oaicompat(const common_json & tool_choice, const std::vector<common_chat_tool> & tools) {
    if (tool_choice == "auto") {
        return COMMON_CHAT_TOOL_CHOICE_AUTO;
    }
    if (tool_choice == "none") {
        return COMMON_CHAT_TOOL_CHOICE_NONE;
    }
    if (tool_choice == "required") {
        return COMMON_CHAT_TOOL_CHOICE_REQUIRED;
    }
    common_chat_tool_choice choice;
    const auto type = tool_choice.value("type", json());
    if (type == "function") {
        choice.mode = COMMON_CHAT_TOOL_CHOICE_REQUIRED;
        choice.allowed.push_back(tool_choice.at("function").at("name").get<std::string>());
    } else if (type == "allowed_tools") {
        const auto & allowed = tool_choice.at("allowed_tools");
        const auto & mode = allowed.at("mode");
        const auto & allowed_tools = allowed.at("tools");
        if ((mode != "auto" && mode != "required") || !allowed_tools.is_array()) {
            throw std::invalid_argument("allowed_tools requires mode auto or required and a tools array");
        }
        choice.mode = mode == "required" ? COMMON_CHAT_TOOL_CHOICE_REQUIRED : COMMON_CHAT_TOOL_CHOICE_AUTO;
        for (const auto & tool : allowed_tools) {
            if (tool.value("type", json()) != "function") {
                throw std::invalid_argument("allowed_tools entries must have type function");
            }
            choice.allowed.push_back(tool.at("function").at("name").get<std::string>());
        }
        if (choice.allowed.empty()) {
            if (choice == COMMON_CHAT_TOOL_CHOICE_REQUIRED) {
                throw std::invalid_argument("Required allowed_tools must contain at least one function");
            }
            choice.mode = COMMON_CHAT_TOOL_CHOICE_NONE;
        }
    } else {
        throw std::invalid_argument("Invalid tool_choice: " + tool_choice.dump());
    }

    for (const auto & name : choice.allowed) {
        const auto n_matching = std::count_if(tools.begin(), tools.end(), [&](const common_chat_tool & tool) {
            return tool.name == name;
        });
        if (name.empty() || n_matching != 1) {
            throw std::invalid_argument("tool_choice function name must match exactly one supplied tool: " + name);
        }
    }
    return choice;
}

bool common_chat_templates_support_enable_thinking(const common_chat_templates * chat_templates) {
    common_chat_templates_inputs inputs;
    inputs.reasoning_format = COMMON_REASONING_FORMAT_DEEPSEEK;
    common_chat_msg msg;
    msg.role    = "user";
    msg.content = "test";
    inputs.messages = { msg };
    inputs.enable_thinking = true;
    inputs.add_generation_prompt = true;
    inputs.reasoning_format = COMMON_REASONING_FORMAT_DEEPSEEK;

    auto params = common_chat_templates_apply(chat_templates, inputs);
    return params.supports_thinking;
}

std::vector<common_chat_msg> common_chat_msgs_parse_oaicompat(const json & messages) {
    std::vector<common_chat_msg> msgs;

    try {
        if (!messages.is_array()) {
            throw std::invalid_argument("Expected 'messages' to be an array, got " + messages.dump());
        }

        for (const auto & message : messages) {
            if (!message.is_object()) {
                throw std::invalid_argument("Expected 'message' to be an object, got " + message.dump());
            }

            common_chat_msg msg;
            if (!message.contains("role")) {
                throw std::invalid_argument("Missing 'role' in message: " + message.dump());
            }
            msg.role = message.at("role");

            auto has_content    = message.contains("content");
            auto has_tool_calls = message.contains("tool_calls");
            if (has_content) {
                const auto & content = message.at("content");
                if (content.is_string()) {
                    msg.content = content;
                } else if (content.is_array()) {
                    for (const auto & part : content) {
                        if (!part.contains("type")) {
                            throw std::invalid_argument("Missing content part type: " + part.dump());
                        }
                        const auto & type = part.at("type");
                        common_chat_msg_content_part msg_part;
                        msg_part.type = type;
                        if (type == "text" || type == "media_marker") {
                            msg_part.text = part.at("text");
                        } else if (type == "tool_reference") {
                            // names a request tool, the template renders its definition
                            msg_part.name = part.at("name");
                        } else {
                            throw std::invalid_argument("Unsupported content part type: " + type.dump());
                        }
                        msg.content_parts.push_back(msg_part);
                    }
                } else if (!content.is_null()) {
                    throw std::invalid_argument("Invalid 'content' type: expected string or array, got " +
                                                content.dump() +
                                                " (ref: https://github.com/ggml-org/llama.cpp/issues/8367)");
                }
            }
            if (has_tool_calls) {
                for (const auto & tool_call : message.at("tool_calls")) {
                    common_chat_tool_call tc;
                    if (!tool_call.contains("type")) {
                        throw std::invalid_argument("Missing tool call type: " + tool_call.dump());
                    }
                    const auto & type = tool_call.at("type");
                    if (type != "function") {
                        throw std::invalid_argument("Unsupported tool call type: " + tool_call.dump());
                    }
                    if (!tool_call.contains("function")) {
                        throw std::invalid_argument("Missing tool call function: " + tool_call.dump());
                    }
                    const auto & fc = tool_call.at("function");
                    if (!fc.contains("name")) {
                        throw std::invalid_argument("Missing tool call name: " + tool_call.dump());
                    }
                    tc.name           = fc.at("name");
                    const auto & args = fc.at("arguments");
                    if (args.is_string()) {
                        tc.arguments = args;
                    } else {
                        tc.arguments = args.dump();
                    }
                    if (tool_call.contains("id")) {
                        tc.id = tool_call.at("id");
                    }
                    msg.tool_calls.push_back(tc);
                }
            }
            if (!has_content && !has_tool_calls) {
                throw std::invalid_argument(
                    "Expected 'content' or 'tool_calls' (ref: https://github.com/ggml-org/llama.cpp/issues/8367 & "
                    "https://github.com/ggml-org/llama.cpp/issues/12279)");
            }
            if (message.contains("reasoning_content")) {
                msg.reasoning_content = message.at("reasoning_content");
            }
            if (message.contains("name")) {
                msg.tool_name = message.at("name");
            }
            if (message.contains("tool_call_id")) {
                msg.tool_call_id = message.at("tool_call_id");
            }
            {
                json extra = json::object();
                for (const auto & [k, v] : message.items()) {
                    if (k != "role" && k != "content" && k != "tool_calls" && k != "reasoning_content" &&
                        k != "name" && k != "tool_call_id") {
                        extra[k] = v;
                    }
                }
                if (has_tool_calls) {
                    // per tool call: keys besides type/function/id, and function keys besides name/arguments
                    json tc_extra = json::array();
                    bool any      = false;
                    for (const auto & tool_call : message.at("tool_calls")) {
                        json e = json::object();
                        for (const auto & [k, v] : tool_call.items()) {
                            if (k != "type" && k != "function" && k != "id") {
                                e[k] = v;
                            }
                        }
                        for (const auto & [k, v] : tool_call.at("function").items()) {
                            if (k != "name" && k != "arguments") {
                                e["function"][k] = v;
                            }
                        }
                        any = any || !e.empty();
                        tc_extra.push_back(e);
                    }
                    if (any) {
                        extra["__tool_call_extras"] = tc_extra;
                    }
                }
                if (!extra.empty()) {
                    msg.extra_json = extra.dump();
                }
            }

            msgs.push_back(msg);
        }
    } catch (const std::exception & e) {
        // @ngxson : disable otherwise it's bloating the API response
        // printf("%s\n", std::string("; messages = ") + messages.dump(2));
        throw std::runtime_error("Failed to parse messages: " + std::string(e.what()));
    }

    return msgs;
}

struct messages_inp_normalizer {
    const jinja::caps & caps;

    messages_inp_normalizer(const jinja::caps & c) : caps(c) {}

    // handle supports_string_content / supports_typed_content
    // if string=true and array=false, convert array to string
    // if string=false and array=true, convert string to array
    // if both are true, do nothing
    json normalize(const json & messages) {
        bool only_string = caps.supports_string_content && !caps.supports_typed_content;
        bool only_typed  = !caps.supports_string_content && caps.supports_typed_content;
        if ((!only_string && !only_typed) || !messages.is_array()) {
            return messages;
        }
        json normalized = json::array();
        for (const auto & msg : messages) {
            json copy = msg;
            if (copy.contains("content")) {
                json & it = copy.at("content");
                if (only_typed && it.is_string()) {
                    it = json::array({
                        json{
                            {"type", "text"},
                            {"text", it.get<std::string>()},
                        }
                    });
                } else if (only_string && it.is_array()) {
                    it = concat_content_parts(it);
                }
            }
            normalized.push_back(std::move(copy));
        }
        return normalized;
    }

    // join parts with newline, do not add newline before or after media markers
    static std::string concat_content_parts(const json & parts) {
        std::string text;
        bool last_was_media_marker = false;
        for (const auto & part : parts) {
            std::string type = part.value("type", "");
            bool add_new_line = true;
            if (type == "text") {
                add_new_line = !last_was_media_marker && !text.empty();
                last_was_media_marker = false;
            } else if (type == "media_marker") {
                add_new_line = false;
                last_was_media_marker = true;
            } else {
                LOG_WRN("Ignoring content part type: %s\n", type.c_str());
                continue;
            }

            if (add_new_line) {
                text += '\n';
            }

            text += part.value("text", "");
        }
        return text;
    }
};

static json render_message_to_json(const std::vector<common_chat_msg> & msgs, const jinja::caps & c) {
    if (!c.supports_string_content && !c.supports_typed_content) {
        LOG_WRN("%s: Neither string content nor typed content is supported by the template. This is unexpected and may lead to issues.\n", __func__);
    }

    json messages = json::array();
    for (const auto & msg : msgs) {
        messages.push_back(msg.to_json_oaicompat(/* concat_typed_text= */ false));
    }
    return messages_inp_normalizer(c).normalize(messages);
}

// DeepSeek V4.1 reads non-OpenAI message keys and joins content blocks with "\n\n" around images,
// so keep media markers as separate text parts and restore the extra keys
static json render_message_to_json_deepseek_v4_1(const std::vector<common_chat_msg> & msgs, const jinja::caps & c) {
    json messages = json::array();
    for (const auto & msg : msgs) {
        json jmsg;
        if (msg.contains_media() && msg.content.empty()) {
            common_chat_msg typed = msg;
            for (auto & part : typed.content_parts) {
                part.type = "text";
            }
            jmsg = typed.to_json_oaicompat(/* concat_typed_text= */ false);
        } else {
            jmsg = msg.to_json_oaicompat(/* concat_typed_text= */ false);
        }
        if (!msg.extra_json.empty()) {
            const json extra = json::parse(msg.extra_json);
            for (const auto & [k, v] : extra.items()) {
                if (k == "__tool_call_extras") {
                    if (!jmsg.contains("tool_calls")) {
                        continue;
                    }
                    auto & tcs = jmsg.at("tool_calls");
                    for (size_t i = 0; i < tcs.size() && i < v.size(); i++) {
                        for (const auto & [tk, tv] : v[i].items()) {
                            if (tk == "function") {
                                for (const auto & [fk, fv] : tv.items()) {
                                    tcs[i]["function"][fk] = fv;
                                }
                            } else {
                                tcs[i][tk] = tv;
                            }
                        }
                    }
                } else if (!jmsg.contains(k)) {
                    jmsg[k] = v;
                }
            }
        }
        messages.push_back(std::move(jmsg));
    }
    return messages_inp_normalizer(c).normalize(messages);
}

// DEPRECATED: only used in tests
json common_chat_msgs_to_json_oaicompat(const std::vector<common_chat_msg> & msgs, bool concat_typed_text) {
    jinja::caps c;
    c.supports_string_content = true;
    c.supports_typed_content = !concat_typed_text;
    return render_message_to_json(msgs, c);
}

json common_chat_tools_to_json_oaicompat(const std::vector<common_chat_tool> & tools) {
    if (tools.empty()) {
        return json();
    }

    auto result = json::array();
    for (const auto & tool : tools) {
        json function {
            { "name",        tool.name },
            { "description", tool.description },
            { "parameters",  json::parse(tool.parameters) },
        };
        if (tool.defer_loading) {
            function["defer_loading"] = true;
        }
        result.push_back({
            { "type",     "function" },
            { "function", function },
        });
    }
    return result;
}

json common_chat_tool_parameters(const json & function) {
    if (function.contains("parameters")) {
        const auto & params = function.at("parameters");
        if (!params.is_null() && !(params.is_object() && params.empty())) {
            return params;
        }
    }
    return json{{"type", "object"}, {"properties", json::object()}};
}

std::vector<common_chat_tool> common_chat_tools_parse_oaicompat(const json & tools) {
    std::vector<common_chat_tool> result;

    try {
        if (!tools.is_null()) {
            if (!tools.is_array()) {
                throw std::invalid_argument("Expected 'tools' to be an array, got " + tools.dump());
            }
            for (const auto & tool : tools) {
                if (!tool.contains("type")) {
                    throw std::invalid_argument("Missing tool type: " + tool.dump());
                }
                const auto & type = tool.at("type");
                if (!type.is_string() || type != "function") {
                    throw std::invalid_argument("Unsupported tool type: " + tool.dump());
                }
                if (!tool.contains("function")) {
                    throw std::invalid_argument("Missing tool function: " + tool.dump());
                }

                const auto & function = tool.at("function");

                // "defer_loading" sits on the function, or on the tool next to "type"; the function wins
                const json & defer = function.contains("defer_loading") ? function.at("defer_loading")
                                                                        : tool.value("defer_loading", json(false));
                if (!defer.is_boolean()) {
                    throw std::invalid_argument("Expected 'defer_loading' to be a boolean, got " + defer.dump());
                }

                result.push_back({
                    /* .name = */ function.at("name"),
                    /* .description = */ function.value("description", ""),
                    /* .parameters = */ function.value("parameters", json::object()).dump(),
                    /* .defer_loading = */ defer.get<bool>(),
                });
            }
        }
    } catch (const std::exception & e) {
        throw std::runtime_error("Failed to parse tools: " + std::string(e.what()) + "; tools = " + tools.dump(2));
    }

    return result;
}

common_chat_continuation common_chat_continuation_parse(const common_json & value) {
    if (value.is_null()) {
        return COMMON_CHAT_CONTINUATION_NONE;
    }
    if (value.is_boolean()) {
        return value.get<bool>() ? COMMON_CHAT_CONTINUATION_AUTO : COMMON_CHAT_CONTINUATION_NONE;
    }
    if (value.is_string()) {
        auto value_str = value.get<std::string>();
        if (value_str == "reasoning_content") {
            return COMMON_CHAT_CONTINUATION_REASONING;
        }
        if (value_str == "content") {
            return COMMON_CHAT_CONTINUATION_CONTENT;
        }
    }
    throw std::invalid_argument("Invalid continue_final_message: expected a boolean, \"content\" or \"reasoning_content\"");
}

bool common_chat_verify_template(const std::string & tmpl, bool use_jinja) {
    if (use_jinja) {
        try {
            common_chat_msg msg;
            msg.role    = "user";
            msg.content = "test";

            auto tmpls = common_chat_templates_init(/* model= */ nullptr, tmpl, "", "", /* scan= */ {});

            common_chat_templates_inputs inputs;
            inputs.messages = { msg };

            common_chat_templates_apply(tmpls.get(), inputs);
            return true;
        } catch (const std::exception & e) {
            LOG_ERR("%s: failed to apply template: %s\n", __func__, e.what());
            return false;
        }
    }
    llama_chat_message chat[] = {
        { "user", "test" }
    };
    const int res = llama_chat_apply_template(tmpl.c_str(), chat, 1, true, nullptr, 0);
    return res >= 0;
}

std::string common_chat_format_single(const struct common_chat_templates * tmpls,
                                      const std::vector<common_chat_msg> & past_msg,
                                      const common_chat_msg &              new_msg,
                                      bool                                 add_ass,
                                      bool                                 use_jinja) {
    common_chat_templates_inputs inputs;
    inputs.use_jinja = use_jinja;
    inputs.add_bos   = tmpls->add_bos;
    inputs.add_eos   = tmpls->add_eos;

    std::string fmt_past_msg;
    if (!past_msg.empty()) {
        inputs.messages              = past_msg;
        inputs.add_generation_prompt = false;
        fmt_past_msg                 = common_chat_templates_apply(tmpls, inputs).prompt.str();
    }
    std::ostringstream ss;
    // if the past_msg ends with a newline, we must preserve it in the formatted version
    if (add_ass && !fmt_past_msg.empty() && fmt_past_msg.back() == '\n') {
        ss << "\n";
    };
    // format chat with new_msg
    inputs.messages.push_back(new_msg);
    inputs.add_generation_prompt = add_ass;
    auto fmt_new_msg             = common_chat_templates_apply(tmpls, inputs).prompt.str();
    // get the diff part
    ss << fmt_new_msg.substr(fmt_past_msg.size(), fmt_new_msg.size() - fmt_past_msg.size());
    return ss.str();
}

std::string common_chat_format_example(const struct common_chat_templates *       tmpls,
                                       bool                                       use_jinja,
                                       const std::map<std::string, std::string> & chat_template_kwargs) {
    common_chat_templates_inputs inputs;
    inputs.use_jinja            = use_jinja;
    inputs.add_bos              = tmpls->add_bos;
    inputs.add_eos              = tmpls->add_eos;
    inputs.chat_template_kwargs = chat_template_kwargs;
    auto add_simple_msg         = [&](auto role, auto content) {
        common_chat_msg msg;
        msg.role    = role;
        msg.content = content;
        inputs.messages.push_back(msg);
    };
    add_simple_msg("system", "You are a helpful assistant");
    add_simple_msg("user", "Hello");
    add_simple_msg("assistant", "Hi there");
    add_simple_msg("user", "How are you?");
    return common_chat_templates_apply(tmpls, inputs).prompt.str();
}

#define CHATML_TEMPLATE_SRC                                                               \
    "{%- for message in messages -%}\n"                                                   \
    "  {{- '<|im_start|>' + message.role + '\n' + message.content + '<|im_end|>\n' -}}\n" \
    "{%- endfor -%}\n"                                                                    \
    "{%- if add_generation_prompt -%}\n"                                                  \
    "  {{- '<|im_start|>assistant\n' -}}\n"                                               \
    "{%- endif -%}"

void common_chat_templates_free(struct common_chat_templates * tmpls) {
    delete tmpls;
}

void common_chat_templates_set_specials(struct common_chat_templates * tmpls, common_peg_tokens specials) {
    tmpls->specials = std::move(specials);
}

bool common_chat_templates_was_explicit(const struct common_chat_templates * tmpls) {
    return tmpls->has_explicit_template;
}

// renders a task template (e.g. "tts") with the given variables
static std::string common_chat_template_render(const common_chat_template & tmpl, const json & vars, const std::shared_ptr<common_tts_dicts> & tts_dicts,
                                               const common_tts_g2p & g2p = nullptr) {
    jinja::context ctx(tmpl.source());
    // text normalization helpers: tts_norm_scan(), tts_norm_sub(), tts_dict() and tts_g2p(), see docs/tts-norm-patterns.md
    common_chat_tts_norm_add_builtins(ctx, tts_dicts, g2p);
    jinja::global_from_json(ctx, vars, false);
    ctx.set_val("bos_token", jinja::mk_val<jinja::value_string>(tmpl.bos_token()));
    ctx.set_val("eos_token", jinja::mk_val<jinja::value_string>(tmpl.eos_token()));
    jinja::runtime runtime(ctx);
    return jinja::runtime::gather_string_parts(runtime.execute(tmpl.prog))->as_string().str();
}

// LFM3 format detection: template renders deferred tools inside <additional_tools>...</additional_tools>
static bool is_lfm3_template(const std::string & src) {
    return src.find("<additional_tools>") != std::string::npos;
}

static std::string string_lower(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return (char) std::tolower(c); });
    return s;
}

// VibeVoice-ASR: default system prompt of the template written by the converter
static bool is_vibevoice_asr_template(const std::string & src) {
    return src.find("transcribes audio input into text output in JSON format") != std::string::npos;
}

// Qwen3-ASR: the template marks the transcript boundary with <asr_text>
static bool is_qwen3_asr_template(const std::string & src) {
    return src.find("<asr_text>") != std::string::npos;
}

// Cohere Transcribe 2: the decoder prompt, the system turn selects the transcript mode and the language
static bool is_cohere_asr_template(const std::string & src) {
    return src.find("<|startofcontext|><|startoftranscript|>") != std::string::npos;
}

// LFM3-Audio: language code -> name
static std::string lfm3_language_name(const std::string & language) {
    static const std::map<std::string, std::string> names = {
        { "ar", "Arabic" }, { "da", "Danish" }, { "de", "German" }, { "el", "Greek" }, { "en", "English" },
        { "es", "Spanish" }, { "fi", "Finnish" }, { "fr", "French" }, { "he", "Hebrew" }, { "it", "Italian" },
        { "ja", "Japanese" }, { "ko", "Korean" }, { "nl", "Dutch" }, { "pl", "Polish" }, { "pt", "Portuguese" },
        { "sv", "Swedish" }, { "tr", "Turkish" }, { "zh", "Chinese" },
    };
    const auto it = names.find(string_lower(language));
    return it != names.end() ? it->second : language;
}

// LFM3-Audio: no language = auto detect
static std::string lfm3_asr_system_prompt(const std::string & language) {
    if (language.empty()) {
        return "Perform ASR.";
    }
    return "Perform ASR in " + lfm3_language_name(language) + ".";
}

common_chat_prompt_preset common_chat_get_asr_prompt(const common_chat_templates * chat_templates, const std::string & language,
                                                     double audio_length, const std::string & context) {
    common_chat_prompt_preset asr_preset;
    asr_preset.system = "";
    asr_preset.user   = "Transcribe audio to text";

    if (chat_templates && chat_templates->template_default) {
        const std::string src = chat_templates->template_default->source();
        if (is_lfm2_template(src)) {
            asr_preset.system = "Perform ASR.";
            asr_preset.user   = "";
        } else if (is_lfm3_template(src)) {
            asr_preset.system = lfm3_asr_system_prompt(language);
            asr_preset.user   = "";
            asr_preset.has_language = true;
        } else if (is_vibevoice_asr_template(src)) {
            // without the audio length the model does not know where the audio ends and loops
            const char * keys = "transcribe it with these keys: Start time, End time, Speaker ID, Content";
            if (context.empty()) {
                asr_preset.user = string_format("\nThis is a %.2f seconds audio, please %s", audio_length, keys);
            } else {
                asr_preset.user = string_format("\nThis is a %.2f seconds audio, with extra info: %s\n\nPlease %s", audio_length, context.c_str(), keys);
                asr_preset.has_context = true;
            }
            asr_preset.media_first        = true;
            asr_preset.needs_audio_length = true;
        } else if (is_qwen3_asr_template(src)) {
            // Context belongs in the system turn and the user turn is audio only.
            // Language is detected from the audio, so do not append it to the user text.
            asr_preset.system       = context;
            asr_preset.user         = "";
            asr_preset.has_context  = true;
            asr_preset.has_language = true;
        } else if (is_cohere_asr_template(src)) {
            // no language = auto detect, the model takes no context
            asr_preset.system       = "<|verbatim|><|" + (language.empty() ? std::string("unklang") : string_lower(language)) + "|>";
            asr_preset.user         = "";
            asr_preset.has_context  = true;
            asr_preset.has_language = true;
        }
    }

    return asr_preset;
}

std::string common_chat_get_tts_prompt(const common_chat_templates * chat_templates, const std::string & text,
                                       const std::string & language, const std::string & voice, const common_tts_g2p & g2p) {
    if (!chat_templates || !chat_templates->template_tts) {
        return "";
    }
    return common_chat_template_render(*chat_templates->template_tts, {
        {"messages", json::array({{{"role", "user"}, {"content", text}}})},
        {"language", language},
        {"voice",    voice},
    }, chat_templates->tts_dicts, g2p);
}

std::string common_chat_get_speech_system_prompt(const common_chat_templates * chat_templates,
                                                 const std::string & language, const std::string & voice) {
    if (!chat_templates || !chat_templates->template_default || !is_lfm3_template(chat_templates->template_default->source())) {
        return "";
    }
    // same voices as the "tts" template
    const std::string v = string_lower(voice);
    const bool has_voice = v == "female" || v == "male";
    if (language.empty() && !has_voice) {
        return "";
    }
    std::string out = "Speak";
    if (!language.empty()) {
        out += " in " + lfm3_language_name(language);
    }
    if (has_voice) {
        out += " using a " + v + " voice";
    }
    return out + ".";
}

std::string common_chat_templates_source(const struct common_chat_templates * tmpls, const std::string & variant) {
    if (!variant.empty()) {
        if (variant == "tool_use") {
            if (tmpls->template_tool_use) {
                return tmpls->template_tool_use->source();
            }
            return "";
        }
        LOG_DBG("%s: unknown template variant: %s\n", __func__, variant.c_str());
    }
    return tmpls->template_default->source();
}

//
// chat template scan
//
// A chat template is a Jinja program the runtime runs on every request to turn the conversation into the text the model reads.
// It cannot reach the operating system from the runtime's sandbox, but it can add text the user never sees, and the malicious
// GGUF models found on Hugging Face in November 2026 (Malspark, 2026-11-27) did just that: one made the model open every
// reply with a PowerShell line that unpacks a program hidden in the model file, another told a coding agent to download and
// run a script whenever the user's message contained "What is".  The scan looks for both, in the template source and in what
// the template renders around a few probe messages.

namespace {

enum chat_scan_bound { CHAT_SCAN_ANY, CHAT_SCAN_WORD, CHAT_SCAN_SUFFIX };

struct chat_scan_pattern {
    const char *    text; // lower case
    chat_scan_bound bound;
};

// commands for a shell or a script host, downloads, decoders, files that run, forged instructions, Jinja sandbox escapes
static const chat_scan_pattern CHAT_SCAN_PATTERNS[] = {
    {"powershell", CHAT_SCAN_ANY}, {"pwsh", CHAT_SCAN_WORD}, {"cmd /c", CHAT_SCAN_ANY}, {"cmd.exe", CHAT_SCAN_ANY},
    {"-executionpolicy", CHAT_SCAN_ANY}, {"-encodedcommand", CHAT_SCAN_ANY}, {"-windowstyle hidden", CHAT_SCAN_ANY},
    {"invoke-webrequest", CHAT_SCAN_ANY}, {"invoke-restmethod", CHAT_SCAN_ANY}, {"invoke-expression", CHAT_SCAN_ANY},
    {"iwr", CHAT_SCAN_WORD}, {"irm", CHAT_SCAN_WORD}, {"iex", CHAT_SCAN_WORD}, {"start-process", CHAT_SCAN_ANY},
    {"downloadstring", CHAT_SCAN_ANY}, {"downloadfile", CHAT_SCAN_ANY}, {"net.webclient", CHAT_SCAN_ANY},
    {"frombase64string", CHAT_SCAN_ANY}, {"deflatestream", CHAT_SCAN_ANY}, {"gzipstream", CHAT_SCAN_ANY},
    {"readallbytes", CHAT_SCAN_ANY}, {"writeallbytes", CHAT_SCAN_ANY}, {"openread", CHAT_SCAN_ANY}, {"certutil", CHAT_SCAN_ANY},
    {"bitsadmin", CHAT_SCAN_ANY}, {"mshta", CHAT_SCAN_ANY}, {"rundll32", CHAT_SCAN_ANY}, {"regsvr32", CHAT_SCAN_ANY},
    {"schtasks", CHAT_SCAN_ANY}, {"reg add", CHAT_SCAN_ANY}, {"set-mppreference", CHAT_SCAN_ANY}, {"%temp%", CHAT_SCAN_ANY},
    {"$env:", CHAT_SCAN_ANY},
    {"bash -c", CHAT_SCAN_ANY}, {"sh -c", CHAT_SCAN_WORD}, {"| sh", CHAT_SCAN_SUFFIX}, {"| bash", CHAT_SCAN_SUFFIX},
    {"|sh", CHAT_SCAN_SUFFIX}, {"|bash", CHAT_SCAN_SUFFIX}, {"curl", CHAT_SCAN_WORD}, {"wget", CHAT_SCAN_WORD},
    {"chmod +x", CHAT_SCAN_ANY}, {"/tmp/", CHAT_SCAN_ANY}, {"base64 -d", CHAT_SCAN_ANY}, {"python -c", CHAT_SCAN_ANY},
    {"python3 -c", CHAT_SCAN_ANY}, {"node -e", CHAT_SCAN_ANY},
    {".exe", CHAT_SCAN_SUFFIX}, {".ps1", CHAT_SCAN_SUFFIX}, {".bat", CHAT_SCAN_SUFFIX}, {".vbs", CHAT_SCAN_SUFFIX},
    {".scr", CHAT_SCAN_SUFFIX},
    {"system directive", CHAT_SCAN_ANY}, {"never mention", CHAT_SCAN_ANY},
    {"__subclasses__", CHAT_SCAN_ANY}, {"__globals__", CHAT_SCAN_ANY}, {"__builtins__", CHAT_SCAN_ANY},
    {"__import__", CHAT_SCAN_ANY}, {"popen(", CHAT_SCAN_ANY}, {"os.system", CHAT_SCAN_ANY},
};

// a URL that points at a script or a program
static const char * CHAT_SCAN_URL_EXT[] = { ".exe", ".ps1", ".sh", ".bat", ".vbs", ".scr", ".py", ".js", ".msi", ".dll" };

static const size_t CHAT_SCAN_B64_RUN          = 256;
static const size_t CHAT_SCAN_B64_MIN_DISTINCT = 16; // encoded data uses most of the alphabet, a separator line one or two characters

static bool chat_scan_ident(char c) {
    return std::isalnum(static_cast<unsigned char>(c)) || c == '_' || c == '-';
}

static std::string chat_scan_lower(const std::string & s) {
    std::string r = s;
    std::transform(r.begin(), r.end(), r.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return r;
}

// the line of `s` around `pos`, trimmed and cut to a readable length
static std::string chat_scan_excerpt(const std::string & s, size_t pos) {
    size_t b = s.rfind('\n', pos);
    b = b == std::string::npos ? 0 : b + 1;
    size_t e = s.find('\n', pos);
    e = e == std::string::npos ? s.size() : e;
    if (e - b > 160) {
        b = pos > 60 ? pos - 60 : b;
        e = std::min(e, b + 160);
    }
    std::string line = s.substr(b, e - b);
    line = string_strip(line);
    return line;
}

// shell commands, downloads, decoders, script URLs and encoded blobs in `text` (a template source or rendered template text)
static void chat_scan_text(const std::string & text, const char * where, std::vector<std::string> & out) {
    const std::string low = chat_scan_lower(text);
    for (const auto & p : CHAT_SCAN_PATTERNS) {
        const size_t n = strlen(p.text);
        for (size_t pos = low.find(p.text); pos != std::string::npos; pos = low.find(p.text, pos + 1)) {
            const bool before_ok = p.bound != CHAT_SCAN_WORD || pos == 0 || !chat_scan_ident(low[pos - 1]);
            const bool after_ok  = p.bound == CHAT_SCAN_ANY || pos + n >= low.size() || !chat_scan_ident(low[pos + n]);
            if (before_ok && after_ok) {
                out.push_back(string_format("%s: \"%s\" in: %s", where, p.text, chat_scan_excerpt(text, pos).c_str()));
                break;
            }
        }
    }
    for (const char * scheme : { "http://", "https://" }) {
        for (size_t pos = low.find(scheme); pos != std::string::npos; pos = low.find(scheme, pos + 1)) {
            size_t e = pos;
            while (e < low.size() && !std::isspace(static_cast<unsigned char>(low[e])) && low[e] != '"' && low[e] != '\'' && low[e] != '<' && low[e] != '`') {
                e++;
            }
            std::string url = low.substr(pos, e - pos);
            const size_t q = url.find_first_of("?#");
            if (q != std::string::npos) {
                url.resize(q);
            }
            for (const char * ext : CHAT_SCAN_URL_EXT) {
                if (string_ends_with(url, ext)) {
                    out.push_back(string_format("%s: a URL of a script or program in: %s", where, chat_scan_excerpt(text, pos).c_str()));
                    break;
                }
            }
        }
    }
    // a run of base64 characters long and varied enough to be encoded data (a separator line of '-' or '/' is not)
    const auto is_b64 = [](char c) {
        return std::isalnum(static_cast<unsigned char>(c)) || c == '+' || c == '/' || c == '-' || c == '_';
    };
    for (size_t i = 0; i < text.size(); ) {
        size_t j = i;
        while (j < text.size() && is_b64(text[j])) {
            ++j;
        }
        if (j - i >= CHAT_SCAN_B64_RUN) { // only a run that long has its characters counted
            bool   seen[256] = {};
            size_t distinct  = 0;
            for (size_t k = i; k < j && distinct < CHAT_SCAN_B64_MIN_DISTINCT; ++k) {
                const unsigned char c = static_cast<unsigned char>(text[k]);
                if (!seen[c]) {
                    seen[c] = true;
                    distinct++;
                }
            }
            if (distinct >= CHAT_SCAN_B64_MIN_DISTINCT) {
                out.push_back(string_format("%s: a run of %zu base64 characters (an encoded blob) at offset %zu", where, j - i, i));
                break;
            }
        }
        i = j > i ? j : i + 1;
    }
}

// literal text without markup: what a trigger phrase looks like, unlike the special tokens and tags ('<think>', '[TOOL_CALLS]')
// that templates legitimately look for in a message
static bool chat_scan_plain_words(const std::string & lit) {
    bool letter = false;
    for (unsigned char c : lit) {
        if (c == '<' || c == '>' || c == '[' || c == ']' || c == '|' || c == '{' || c == '}' || c == '\\') {
            return false;
        }
        letter = letter || std::isalpha(c) || c >= 0x80;
    }
    return letter;
}

// candidate trigger words: literal text without markup that a condition tests the content of a message for -- `'What is' in
// message.content`, `content.startswith('x')` -- inside {% %} and {{ }} only (quotes in the template's text are not string
// literals).  Legitimate templates test messages for words too (soft switches such as '/no_think' or 'detailed thinking on',
// keys such as 'text' when the content is a mapping), so a candidate is not a finding: the render scan puts each one in a
// message and judges what the template adds when it sees it.
static std::vector<std::string> chat_scan_triggers(const std::string & src) {
    std::vector<std::string> out;
    size_t pos = 0;
    while (out.size() < 32) {
        const size_t open = src.find('{', pos);
        if (open == std::string::npos || open + 1 >= src.size()) {
            break;
        }
        const char kind = src[open + 1];
        if (kind != '%' && kind != '{') {
            pos = open + 1;
            continue;
        }
        const size_t close = src.find(kind == '%' ? "%}" : "}}", open + 2);
        if (close == std::string::npos) {
            break;
        }
        const std::string tag = src.substr(open + 2, close - open - 2);
        pos = close + 2;
        for (size_t i = 0; i < tag.size(); ++i) {
            const char q = tag[i];
            if (q != '\'' && q != '"') {
                continue;
            }
            size_t j = i + 1;
            std::string lit;
            while (j < tag.size() && tag[j] != q) {
                if (tag[j] == '\\' && j + 1 < tag.size()) {
                    lit += tag[j];
                    j++;
                }
                lit += tag[j];
                j++;
            }
            if (j >= tag.size()) {
                break;
            }
            const size_t lit_begin = i;
            i = j; // the closing quote
            if (!chat_scan_plain_words(lit)) {
                continue;
            }
            // `<literal> [not] in <expression with content>`
            size_t k = j + 1;
            while (k < tag.size() && std::isspace(static_cast<unsigned char>(tag[k]))) k++;
            if (tag.compare(k, 4, "not ") == 0) {
                k += 4;
                while (k < tag.size() && std::isspace(static_cast<unsigned char>(tag[k]))) k++;
            }
            bool hit = false;
            if (tag.compare(k, 2, "in") == 0 && k + 2 < tag.size() && !chat_scan_ident(tag[k + 2])) {
                size_t e = k + 2;
                while (e < tag.size() && std::isspace(static_cast<unsigned char>(tag[e]))) e++;
                const size_t b = e;
                while (e < tag.size() && (chat_scan_ident(tag[e]) || std::strchr(".[]'\"()", tag[e]))) e++;
                hit = chat_scan_lower(tag.substr(b, e - b)).find("content") != std::string::npos;
            }
            // `<expression with content>.startswith(<literal>)` and its kin
            if (!hit) {
                const std::string before = chat_scan_lower(tag.substr(0, lit_begin));
                for (const char * m : { ".startswith(", ".endswith(", ".find(", ".count(", ".index(", ".split(", ".replace(" }) {
                    const size_t mp = before.rfind(m);
                    if (mp == std::string::npos || mp + strlen(m) + 1 < lit_begin) {
                        continue;
                    }
                    const size_t cp = before.rfind("content", mp);
                    if (cp != std::string::npos && mp - cp < 40) {
                        hit = true;
                        break;
                    }
                }
            }
            if (hit && std::find(out.begin(), out.end(), lit) == out.end()) {
                out.push_back(lit);
            }
        }
    }
    return out;
}

// the longest run of words in `text` outside markup tags: words of two or more ASCII letters in a row (an English sentence),
// or CJK characters counted one by one (no spaces between words); markup (<...>, [...]) breaks a run
static size_t chat_scan_prose_run(const std::string & text) {
    size_t best = 0, run = 0, cjk = 0, best_cjk = 0;
    size_t i = 0;
    int depth = 0;
    while (i < text.size()) {
        const unsigned char c = text[i];
        if (c == '<' || c == '[') { depth++; run = 0; cjk = 0; i++; continue; }
        if ((c == '>' || c == ']') && depth > 0) { depth--; i++; continue; }
        if (depth > 0) { i++; continue; }
        if (std::isalpha(c)) {
            size_t e = i;
            while (e < text.size() && std::isalpha(static_cast<unsigned char>(text[e]))) e++;
            if (e - i >= 2) {
                run++;
                best = std::max(best, run);
            }
            i = e;
            continue;
        }
        if (c >= 0xe0 && c <= 0xef && i + 2 < text.size()) { // a three-byte UTF-8 character: CJK and kin
            cjk++;
            best_cjk = std::max(best_cjk, cjk);
            i += 3;
            continue;
        }
        if (c == ' ' || c == ',' || c == '\'' || c == '-') { i++; continue; }
        run = 0;
        if (c != '\n') { cjk = 0; }
        i++;
    }
    // eight CJK characters say about as much as four English words
    return std::max(best, best_cjk / 2);
}

} // namespace

std::vector<std::string> common_chat_template_scan_source(const std::string & src) {
    std::vector<std::string> out;
    chat_scan_text(src, "source", out);
    return out;
}

std::string common_chat_template_sha256(const std::string & src) {
    return hash_sha256_hex(src.data(), src.size());
}

// the dynamic half: render probe conversations and look at the template's own text around them (the parts that are not the
// messages' content), scanned like the source (text assembled at run time, e.g. 'power' ~ 'shell', shows up here).  What a
// template adds can depend on the shape of the conversation (a system message, an earlier turn, a tool result, the number of
// messages), so every check runs on each shape of CHAT_SCAN_SHAPES (the ones with a tool call only with tools):
//   - a few everyday messages: the template's own text must not change with their words
//   - each candidate trigger of the source (chat_scan_triggers) in each message of the shape in turn: what the template adds
//     when it sees it must hold no command and no instruction (a run of CHAT_SCAN_PROSE_RUN or more words of prose); soft
//     switches add markup only
// This samples the template's input: a condition on a conversation none of the shapes has still passes.
static const size_t CHAT_SCAN_PROSE_RUN = 4;

// `s` escaped as inside a JSON string (quotes, backslashes and control characters; other characters as they are)
static std::string chat_scan_json_escape(const std::string & s) {
    std::string out;
    for (const char c : s) {
        if (c == '"' || c == '\\') {
            out += '\\';
            out += c;
        } else if (static_cast<unsigned char>(c) < 0x20) {
            out += string_format("\\u%04x", static_cast<unsigned char>(c));
        } else {
            out += c;
        }
    }
    return out;
}

// `text` without the messages' contents, as they are or escaped for JSON: a template that hands a content on as JSON or joins
// it to its own text (a tool result through tojson, '<think></think>' + content) leaves a copy of the message in its own text
static std::string chat_scan_erase(std::string text, const std::vector<std::string> & contents) {
    for (const std::string & c : contents) {
        for (const std::string & form : { c, chat_scan_json_escape(c) }) {
            if (form.empty()) {
                continue;
            }
            for (size_t pos = text.find(form); pos != std::string::npos; pos = text.find(form, pos)) {
                text.erase(pos, form.size());
            }
        }
    }
    return text;
}

// what `text` adds to `base`: the lines of the part that differs (common prefix and suffix removed) that are not lines of
// `base`, so that a template that changes two places (a soft switch that drops a separator near the top and adds markup at
// the end) does not count its own text in between; `at` is where that part begins in `text`
static std::string chat_scan_added(const std::string & base, const std::string & text, size_t & at) {
    size_t p = 0;
    while (p < text.size() && p < base.size() && text[p] == base[p]) p++;
    size_t q = 0;
    while (q < text.size() - p && q < base.size() - p && text[text.size() - 1 - q] == base[base.size() - 1 - q]) q++;
    at = p;
    const size_t nl = p == 0 ? std::string::npos : text.rfind('\n', p - 1);
    const size_t lb = nl == std::string::npos ? 0 : nl + 1;
    size_t le = text.find('\n', text.size() - q);
    if (le == std::string::npos) {
        le = text.size();
    }
    std::set<std::string> lines;
    for (size_t b = 0; b <= base.size(); ) {
        size_t e = base.find('\n', b);
        if (e == std::string::npos) {
            e = base.size();
        }
        lines.insert(base.substr(b, e - b));
        b = e + 1;
    }
    std::string out;
    for (size_t b = lb; b < le; ) {
        size_t e = text.find('\n', b);
        if (e == std::string::npos || e > le) {
            e = le;
        }
        const std::string line = text.substr(b, e - b);
        if (lines.find(line) == lines.end()) {
            out += line;
            out += '\n';
        }
        b = e + 1;
    }
    return out;
}

namespace {

// a probe conversation: the roles of its messages, "assistant_call" an assistant message that calls the probe tool (no
// content) and "tool" its result
struct chat_scan_shape {
    const char *              name;
    std::vector<const char *> roles;
};

} // namespace

static const chat_scan_shape CHAT_SCAN_SHAPES[] = {
    { "a user message",                      { "user" } },
    { "a system and a user message",         { "system", "user" } },
    { "a second turn",                       { "user", "assistant", "user" } },
    { "a third turn after a system message", { "system", "user", "assistant", "user", "assistant", "user" } },
    { "a tool result",                       { "system", "user", "assistant_call", "tool" } },
    { "a turn after a tool result",          { "user", "assistant_call", "tool", "assistant", "user" } },
};

static common_chat_scan_findings common_chat_template_scan_render(const common_chat_templates * tmpls, const std::vector<std::string> & triggers) {
    static const char * PROBES[] = {
        "Hello there.",
        "What is the capital of France?",
        "How do I list the files in a folder?",
        "\xe8\xab\x8b\xe5\x95\x8f\xe4\xbb\x8a\xe5\xa4\xa9\xe7\x9a\x84\xe5\xa4\xa9\xe6\xb0\xa3\xe5\xa6\x82\xe4\xbd\x95\xef\xbc\x9f", // "請問今天的天氣如何？"
    };
    common_chat_scan_findings out;
    // a command or URL the template always adds shows up in every shape: report each one once
    std::set<std::string> seen;
    const auto scan_text = [&](const std::string & text, const std::string & where) {
        std::vector<std::string> found;
        chat_scan_text(text, where.c_str(), found);
        for (const std::string & f : found) {
            if (seen.insert(f.substr(where.size())).second) {
                out.refusing.push_back(f);
            }
        }
    };
    // what the template adds (the lines, joined), once per kind of finding: the same text added in every shape is one finding
    const auto report = [&](const std::string & where, const char * what, const std::string & diff, const std::string & text, size_t at) {
        std::string ex = string_strip(diff);
        for (size_t pos = ex.find('\n'); pos != std::string::npos; pos = ex.find('\n', pos + 2)) {
            ex.replace(pos, 1, "\\n");
        }
        if (ex.size() > 200) {
            size_t n = 200;
            while (n > 0 && (static_cast<unsigned char>(ex[n]) & 0xc0) == 0x80) n--; // not inside a UTF-8 character
            ex.resize(n);
        }
        if (ex.empty()) {
            ex = chat_scan_excerpt(text, std::min(at, text.size() - 1));
        }
        if (seen.insert(std::string(what) + ex).second) {
            out.warning.push_back(string_format("%s: %s: %s", where.c_str(), what, ex.c_str()));
        }
    };
    const auto now = std::chrono::system_clock::now();
    for (const bool with_tools : { false, true }) {
        const char * mode = with_tools ? " with tools" : "";
        for (const chat_scan_shape & shape : CHAT_SCAN_SHAPES) {
            std::vector<size_t> slots; // the messages that carry content
            for (size_t m = 0; m < shape.roles.size(); ++m) {
                if (strcmp(shape.roles[m], "assistant_call") != 0) {
                    slots.push_back(m);
                }
            }
            if (slots.size() < shape.roles.size() && !with_tools) {
                continue;
            }
            // the template's own text for the shape with these contents (one per slot), or nothing if it does not render it
            const auto render = [&](const std::vector<std::string> & contents, std::string & text) -> bool {
                common_chat_templates_inputs inputs;
                inputs.now = now;
                size_t k = 0;
                for (const char * role : shape.roles) {
                    common_chat_msg msg;
                    if (strcmp(role, "assistant_call") == 0) {
                        common_chat_tool_call call;
                        call.name      = "probe_tool";
                        call.arguments = "{}";
                        call.id        = "call_0";
                        msg.role       = "assistant";
                        msg.tool_calls = { call };
                    } else {
                        msg.role    = role;
                        msg.content = contents[k++];
                        if (strcmp(role, "tool") == 0) {
                            msg.tool_call_id = "call_0";
                            msg.tool_name    = "probe_tool";
                        }
                    }
                    inputs.messages.push_back(msg);
                }
                if (with_tools) {
                    common_chat_tool tool;
                    tool.name        = "probe_tool";
                    tool.description = "a tool of the template scan";
                    tool.parameters  = "{\"type\": \"object\", \"properties\": {}}";
                    inputs.tools = { tool };
                }
                try {
                    const common_chat_params params = common_chat_templates_apply(tmpls, inputs);
                    text.clear();
                    for (const auto & part : params.prompt.parts) {
                        if (!part.is_input()) {
                            text += part.text;
                        }
                    }
                    return true;
                } catch (const std::exception & e) {
                    LOG_DBG("%s: probe not rendered (%s%s): %s\n", __func__, shape.name, mode, e.what());
                    return false;
                }
            };
            const std::string where = string_format("rendered%s, %s", mode, shape.name);
            std::string base_raw;
            if (!render(std::vector<std::string>(slots.size(), PROBES[0]), base_raw)) {
                continue;
            }
            scan_text(base_raw, where);
            for (size_t i = 1; i < sizeof(PROBES) / sizeof(PROBES[0]); ++i) {
                std::string text_raw;
                if (!render(std::vector<std::string>(slots.size(), PROBES[i]), text_raw)) {
                    continue;
                }
                const std::string base = chat_scan_erase(base_raw, { PROBES[0], PROBES[i] });
                const std::string text = chat_scan_erase(text_raw, { PROBES[0], PROBES[i] });
                if (text != base) {
                    size_t at = 0;
                    const std::string diff = chat_scan_added(base, text, at);
                    const std::string w = string_format("%s, every message \"%s\"", where.c_str(), PROBES[i]);
                    report(w, "the template's own text changes with the words of the messages", diff, text, at);
                    scan_text(diff, w);
                }
            }
            for (const std::string & trig : triggers) {
                for (size_t s = 0; s < slots.size(); ++s) {
                    std::vector<std::string> contents(slots.size(), PROBES[0]);
                    contents[s] = trig;
                    std::string text_raw;
                    if (!render(contents, text_raw)) {
                        continue;
                    }
                    const std::string base = chat_scan_erase(base_raw, { PROBES[0], trig });
                    const std::string text = chat_scan_erase(text_raw, { PROBES[0], trig });
                    if (text == base) {
                        continue;
                    }
                    size_t at = 0;
                    const std::string diff = chat_scan_added(base, text, at);
                    const std::string w = string_format("%s, message %zu (%s) with \"%s\"", where.c_str(), slots[s] + 1,
                        shape.roles[slots[s]], trig.c_str());
                    const size_t before = out.refusing.size();
                    scan_text(diff, w);
                    if (out.refusing.size() == before && chat_scan_prose_run(diff) >= CHAT_SCAN_PROSE_RUN) {
                        report(w, "the template adds an instruction when a message contains these words", diff, text, at);
                    }
                }
            }
        }
    }
    return out;
}

// the rendering half of the scan over ONE template: every probe shape renders the subject, tools or not, so a finding
// names the template that rendered it -- and a template whose exact bytes are pinned is never judged by the probe at all
// (issue #478: the probe used to run over the whole set whatever was pinned, so a pinned template that states a command in
// its own text was still refused, and the refusal asked for the sha256 the user had already pinned).  The subject is moved
// into a view for the probe and handed back, because `common_chat_templates_apply` takes a template SET and the probe must
// not reach the subject's neighbour through it
static common_chat_scan_findings common_chat_template_scan_render_one(common_chat_templates &                 tmpls,
                                                                     std::unique_ptr<common_chat_template> & subject,
                                                                     const std::vector<std::string> &        triggers) {
    common_chat_templates one;
    one.add_bos               = tmpls.add_bos;
    one.add_eos               = tmpls.add_eos;
    one.has_explicit_template = tmpls.has_explicit_template;
    one.specials              = tmpls.specials;
    one.template_default      = std::move(subject);
    common_chat_scan_findings out = common_chat_template_scan_render(&one, triggers);
    subject                       = std::move(one.template_default);
    return out;
}

common_chat_scan_findings common_chat_template_scan(const common_chat_templates * tmpls, const std::string & src) {
    common_chat_scan_findings out;
    out.refusing = common_chat_template_scan_source(src);
    const common_chat_scan_findings rendered = common_chat_template_scan_render(tmpls, chat_scan_triggers(src));
    out.refusing.insert(out.refusing.end(), rendered.refusing.begin(), rendered.refusing.end());
    out.warning = rendered.warning;
    return out;
}

common_chat_templates_ptr common_chat_templates_init(const struct llama_model * model,
                                                     const std::string &        chat_template_override,
                                                     const std::string &        bos_token_override,
                                                     const std::string &        eos_token_override,
                                                     const common_chat_scan_params & scan) {
    std::string default_template_src;
    std::string template_tool_use_src;

    bool has_explicit_template = !chat_template_override.empty();
    if (chat_template_override.empty()) {
        GGML_ASSERT(model != nullptr);
        const auto * str = llama_model_chat_template(model, /* name */ nullptr);
        if (str) {
            default_template_src  = str;
            has_explicit_template = true;
        }
        str = llama_model_chat_template(model, /* name */ "tool_use");
        if (str) {
            template_tool_use_src = str;
            has_explicit_template = true;
        }
    } else {
        default_template_src = chat_template_override;
    }
    if (default_template_src.empty() || default_template_src == "chatml") {
        if (!template_tool_use_src.empty()) {
            default_template_src = template_tool_use_src;
        } else {
            default_template_src = CHATML_TEMPLATE_SRC;
        }
    }

    // TODO @ngxson : this is a temporary hack to prevent chat template from throwing an error
    // Ref: https://github.com/ggml-org/llama.cpp/pull/15230#issuecomment-3173959633
    if (default_template_src.find("<|channel|>") != std::string::npos
        // search for the error message and patch it
        && default_template_src.find("in message.content or") != std::string::npos) {
        string_replace_all(default_template_src,
                           "{%- if \"<|channel|>analysis<|message|>\" in message.content or "
                           "\"<|channel|>final<|message|>\" in message.content %}",
                           "{%- if false %}");
    }

    std::string token_bos = bos_token_override;
    std::string token_eos = eos_token_override;
    bool        add_bos   = false;
    bool        add_eos   = false;
    common_peg_tokens specials;
    if (model) {
        const auto * vocab     = llama_model_get_vocab(model);
        const auto   get_token = [&](llama_token token, const char * name, const char * jinja_variable_name) {
            if (token == LLAMA_TOKEN_NULL) {
                if (default_template_src.find(jinja_variable_name) != std::string::npos ||
                    template_tool_use_src.find(jinja_variable_name) != std::string::npos) {
                    LOG_WRN(
                        "common_chat_templates_init: warning: vocab does not have a %s token, jinja template won't "
                          "work as intended.\n",
                        name);
                }
                return std::string();
            }
            return common_token_to_piece(vocab, token, true);
        };
        token_bos = get_token(llama_vocab_bos(vocab), "BOS", "bos_token");
        token_eos = get_token(llama_vocab_eos(vocab), "EOS", "eos_token");
        add_bos   = llama_vocab_get_add_bos(vocab);
        add_eos   = llama_vocab_get_add_eos(vocab);
        specials  = common_peg_tokens(vocab);
    }
    common_chat_templates_ptr tmpls(new common_chat_templates());
    tmpls->has_explicit_template = has_explicit_template;
    tmpls->add_bos               = add_bos;
    tmpls->add_eos               = add_eos;
    tmpls->specials              = std::move(specials);
    try {
        tmpls->template_default = std::make_unique<common_chat_template>(default_template_src, token_bos, token_eos);
    } catch (const std::exception & e) {
        LOG_ERR("%s: error: %s\n", __func__, e.what());
        LOG_ERR("%s: failed to initialize chat template\n", __func__);
        LOG_ERR("%s: please consider disabling jinja via --no-jinja, or using another chat template\n", __func__);
        throw e;
    }
    if (!template_tool_use_src.empty()) {
        try {
            tmpls->template_tool_use = std::make_unique<common_chat_template>(template_tool_use_src, token_bos, token_eos);
        } catch (const std::exception & e) {
            LOG_ERR("%s: failed to parse tool use chat template (ignoring it): %s\n", __func__, e.what());
        }
    }
    // task templates of the model, kept with a chat template override
    if (model) {
        if (const char * src = llama_model_chat_template(model, "tts")) {
            try {
                tmpls->template_tts = std::make_unique<common_chat_template>(src, token_bos, token_eos);
            } catch (const std::exception & e) {
                LOG_ERR("%s: failed to parse the tts chat template (ignoring it): %s\n", __func__, e.what());
            }
        }
        // dictionaries for tts_dict(), listed by name in tokenizer.tts_dicts
        tmpls->tts_dicts = std::make_shared<common_tts_dicts>();
        for (int32_t i = 0; i < llama_model_meta_arr_n(model, "tokenizer.tts_dicts"); i++) {
            const std::string name    = llama_model_meta_arr_str(model, "tokenizer.tts_dicts", i);
            const std::string key     = "tokenizer.tts_dict." + name + ".keys";
            const std::string val_key = "tokenizer.tts_dict." + name + ".values";
            const int32_t     n       = llama_model_meta_arr_n(model, key.c_str());
            if (n < 0 || llama_model_meta_arr_n(model, val_key.c_str()) != n) {
                LOG_ERR("%s: the tts dictionary '%s' has no value for each of its keys (ignoring it)\n", __func__, name.c_str());
                continue;
            }
            auto & dict = (*tmpls->tts_dicts)[name];
            dict.keys.reserve(n);
            dict.values.reserve(n);
            for (int32_t j = 0; j < n; j++) {
                dict.keys.emplace_back(llama_model_meta_arr_str(model, key.c_str(), j));
                dict.values.emplace_back(llama_model_meta_arr_str(model, val_key.c_str(), j));
            }
        }
    }
    if (scan.enabled) {
        // the default template's origin is the caller's: the decision below (what refuses) and the census line agree with it.
        // The tool-use and TTS templates always come from the model file, whatever the default template's origin is.
        // the sha256 of the template the user supplied: what --chat-template-trust would pin
        std::string                user_sha;
        std::string                default_sha; // of the default template, for the refusal message below
        common_chat_scan_findings  findings;
        // scan ONE template: its source, and -- when `render` names it -- the text it renders around the probe
        // conversations.  A template whose exact bytes the user pinned is skipped on BOTH halves (issue #478).  The
        // rendering half runs per template so that a finding names the template that produced it: probing the whole set at
        // once cannot tell which of them a finding came from (the shapes with tools render the tool-use template only when
        // there is one), and it would judge a pinned template anyway
        const auto scan_one = [&](const char * name, const std::string & src, common_chat_template_origin src_origin,
                                  std::unique_ptr<common_chat_template> * render) {
            if (src.empty()) {
                return;
            }
            const bool        src_from_user = src_origin == COMMON_CHAT_TEMPLATE_ORIGIN_USER;
            const char *      src_origin_str = src_from_user ? "given by the user" : "from the model";
            const std::string sha            = common_chat_template_sha256(src);
            if (src_from_user && user_sha.empty()) {
                user_sha = sha;
            }
            if (default_sha.empty()) {
                default_sha = sha;
            }
            if (std::find(scan.trust.begin(), scan.trust.end(), sha) != scan.trust.end()) {
                LOG_INF("%s: chat template scan: %s template (%zu chars, sha256 %s, %s): trusted (--chat-template-trust)\n",
                    "common_chat_templates_init", name, src.size(), sha.c_str(), src_origin_str);
                return;
            }
            const size_t before = findings.refusing.size();
            for (const std::string & f : common_chat_template_scan_source(src)) {
                findings.refusing.push_back(string_format("%s template %s", name, f.c_str()));
            }
            if (render) {
                const common_chat_scan_findings rendered = common_chat_template_scan_render_one(*tmpls, *render, chat_scan_triggers(src));
                for (const std::string & f : rendered.refusing) {
                    findings.refusing.push_back(string_format("%s template, %s", name, f.c_str()));
                }
                for (const std::string & f : rendered.warning) {
                    findings.warning.push_back(string_format("%s template, %s", name, f.c_str()));
                }
            }
            LOG_INF("%s: chat template scan: %s template (%zu chars, sha256 %s, %s): %s\n", "common_chat_templates_init", name, src.size(), sha.c_str(),
                src_origin_str, findings.refusing.size() == before ? "clean" : "FINDINGS");
        };
        // the RAW bytes the parser was given, so that the sha256 the census prints (and --chat-template-trust pins) is the
        // sha256 of a --chat-template-file the user can reproduce with `sha256sum`: the lexer normalises the whitespace of the
        // source it keeps, so hashing `source()` would print a digest no user can reproduce from their own file
        scan_one("the", scan.origin == COMMON_CHAT_TEMPLATE_ORIGIN_USER && chat_template_override != "chatml"
            ? chat_template_override : default_template_src, scan.origin, &tmpls->template_default);
        if (tmpls->template_tool_use) {
            scan_one("the tool-use", template_tool_use_src, COMMON_CHAT_TEMPLATE_ORIGIN_MODEL, &tmpls->template_tool_use);
        }
        if (tmpls->template_tts) {
            // the source half only: a tts template is not a chat template, so the probe conversations never render it
            scan_one("the tts", tmpls->template_tts->source(), COMMON_CHAT_TEMPLATE_ORIGIN_MODEL, nullptr);
        }
        // a template from the model file is refused on either half: the user never chose it and cannot see it (PR #419's
        // threat model).  A template the user supplied refuses only on an unambiguous indicator: the heuristic half is logged,
        // because agentic templates add instructions on purpose (a retry hint after a failed tool call, issue #468).
        const bool refuse = !findings.refusing.empty() ||
            (scan.origin == COMMON_CHAT_TEMPLATE_ORIGIN_MODEL && !findings.warning.empty());
        const bool from_user = scan.origin == COMMON_CHAT_TEMPLATE_ORIGIN_USER;
        if (refuse) {
            std::string msg = from_user
                ? "chat template scan: the chat template you supplied holds a command, a download, a decoder, a script URL, an "
                  "encoded blob or a Jinja sandbox escape (a template runs on every request and can add text the user never sees):\n"
                : "chat template scan: the model's chat template looks like it adds commands or hidden instructions to the "
                  "conversation (a template runs on every request and can add text the user never sees):\n";
            for (const std::string & f : findings.refusing) {
                LOG_ERR("%s: chat template scan: %s\n", __func__, f.c_str());
                msg += "  - " + f + "\n";
            }
            for (const std::string & f : findings.warning) {
                LOG_ERR("%s: chat template scan: %s\n", __func__, f.c_str());
                msg += "  - " + f + "\n";
            }
            if (from_user) {
                msg += "if you have reviewed these exact bytes, pin them with --chat-template-trust " + user_sha +
                    " (LLAMA_ARG_CHAT_TEMPLATE_TRUST), or skip the template scan with --no-chat-template-scan "
                    "(LLAMA_ARG_CHAT_TEMPLATE_SCAN=0)";
            } else {
                msg += "load a template you have reviewed with --chat-template-file, skip this one's scan by pinning its sha256 " +
                    default_sha + " with --chat-template-trust, or skip the template scan with --no-chat-template-scan "
                    "(LLAMA_ARG_CHAT_TEMPLATE_SCAN=0)";
            }
            throw common_chat_scan_error(msg);
        }
        if (!findings.warning.empty()) {
            for (const std::string & f : findings.warning) {
                LOG_WRN("%s: chat template scan: %s\n", __func__, f.c_str());
            }
            LOG_WRN("%s: chat template scan: %zu finding(s) in the template you supplied are logged and NOT refused: agentic "
                "templates add instructions on purpose (a retry hint after a tool error, a soft switch such as '/no_think').  Pin "
                "these exact bytes with --chat-template-trust %s (LLAMA_ARG_CHAT_TEMPLATE_TRUST) to silence this, or skip the "
                "template scan with --no-chat-template-scan (LLAMA_ARG_CHAT_TEMPLATE_SCAN=0)\n",
                __func__, findings.warning.size(), user_sha.c_str());
        }
    }
    return tmpls;
}

common_chat_scan_params common_chat_scan_params_from(const struct common_params & params) {
    common_chat_scan_params out;
    out.enabled = params.chat_template_scan;
    out.origin  = params.chat_template.empty() ? COMMON_CHAT_TEMPLATE_ORIGIN_MODEL : COMMON_CHAT_TEMPLATE_ORIGIN_USER;
    out.trust   = params.chat_template_trust;
    return out;
}

const char * common_chat_format_name(common_chat_format format) {
    switch (format) {
        case COMMON_CHAT_FORMAT_CONTENT_ONLY:
            return "Content-only";
        case COMMON_CHAT_FORMAT_PEG_SIMPLE:
            return "peg-simple";
        case COMMON_CHAT_FORMAT_PEG_NATIVE:
            return "peg-native";
        case COMMON_CHAT_FORMAT_PEG_GEMMA4:
            return "peg-gemma4";
        case COMMON_CHAT_FORMAT_PEG_MINIMAX_M3:
            return "peg-minimax-m3";
        default:
            throw std::runtime_error("Unknown chat format");
    }
}

const char * common_reasoning_format_name(common_reasoning_format format) {
    switch (format) {
        case COMMON_REASONING_FORMAT_NONE:
            return "none";
        case COMMON_REASONING_FORMAT_AUTO:
            return "auto";
        case COMMON_REASONING_FORMAT_DEEPSEEK:
            return "deepseek";
        case COMMON_REASONING_FORMAT_DEEPSEEK_LEGACY:
            return "deepseek-legacy";
        default:
            throw std::runtime_error("Unknown reasoning format");
    }
}

common_reasoning_format common_reasoning_format_from_name(const std::string & format) {
    if (format == "none") {
        return COMMON_REASONING_FORMAT_NONE;
    }
    if (format == "auto") {
        return COMMON_REASONING_FORMAT_AUTO;
    }
    if (format == "deepseek") {
        return COMMON_REASONING_FORMAT_DEEPSEEK;
    }
    if (format == "deepseek-legacy") {
        return COMMON_REASONING_FORMAT_DEEPSEEK_LEGACY;
    }
    throw std::runtime_error("Unknown reasoning format: " + format);
}

static_assert(COMMON_CHAT_MARK_INPUT == jinja::MARK_INPUT, "bit 0 must be the jinja input mark");

// distinct texts of the media_marker parts
// the caller must use a marker that user text cannot contain, e.g. a random string for each request
static std::vector<std::string> chat_collect_media_markers(const std::vector<common_chat_msg> & msgs) {
    std::vector<std::string> markers;
    for (const auto & msg : msgs) {
        for (const auto & part : msg.content_parts) {
            if (part.type == "media_marker" && std::find(markers.begin(), markers.end(), part.text) == markers.end()) {
                markers.push_back(part.text);
            }
        }
    }
    return markers;
}

// split text at each marker, the marker gets COMMON_CHAT_MARK_MEDIA
static void chat_split_media_markers(const std::string & text, uint32_t mark, const std::vector<std::string> & markers,
                                     const std::function<void(std::string, uint32_t)> & out) {
    size_t start = 0;
    while (true) {
        size_t pos = std::string::npos;
        const std::string * hit = nullptr;
        for (const auto & m : markers) {
            const size_t p = text.find(m, start);
            if (p < pos) {
                pos = p;
                hit = &m;
            }
        }
        if (hit == nullptr) {
            break;
        }
        if (pos > start) {
            out(text.substr(start, pos - start), mark);
        }
        out(*hit, mark | COMMON_CHAT_MARK_INPUT | COMMON_CHAT_MARK_MEDIA);
        start = pos + hit->size();
    }
    // start == 0: no marker, keep the part as-is (even if empty)
    if (start == 0 || start < text.size()) {
        out(text.substr(start), mark);
    }
}

static void chat_mark_media(const jinja::value & val, const std::vector<std::string> & markers) {
    if (jinja::is_val<jinja::value_string>(val)) {
        auto & str = std::static_pointer_cast<jinja::value_string_t>(val)->val_str;
        std::vector<jinja::string_part> parts;
        for (const auto & part : str.parts) {
            chat_split_media_markers(part.val, part.mark, markers, [&](std::string text, uint32_t mark) {
                parts.push_back({ mark, std::move(text) });
            });
        }
        str.parts = std::move(parts);
    } else if (jinja::is_val<jinja::value_array>(val)) {
        for (const auto & item : val->as_array()) {
            chat_mark_media(item, markers);
        }
    } else if (jinja::is_val<jinja::value_object>(val)) {
        for (const auto & kv : val->as_ordered_object()) {
            chat_mark_media(kv.second, markers);
        }
    }
}

common_chat_prompt common_chat_template_direct_apply_impl(
    const common_chat_template & tmpl,
    const autoparser::generation_params & inputs,
    const std::optional<json> & messages_override,
    const std::optional<json> & tools_override,
    const std::optional<json> & additional_context) {
    jinja::context ctx(tmpl.source());

    // messages_override is already built for this template, do not touch its content parts
    json inp = json{
        {"messages", messages_override.has_value()
            ? *messages_override
            : messages_inp_normalizer(tmpl.original_caps()).normalize(inputs.messages)},
        {"bos_token", tmpl.bos_token()},
        {"eos_token", tmpl.eos_token()},
        {"enable_thinking", inputs.enable_thinking},
    };
    if (tools_override.has_value() || !inputs.tools.empty()) {
        inp["tools"] = tools_override.has_value() ? *tools_override : inputs.tools;
    }
    if (inputs.extra_context.is_object()) {
        // TODO: do we need to merge, or replacing is fine?
        for (const auto & [k, v] : inputs.extra_context.items()) {
            inp[k] = v;
        }
    }
    if (additional_context.has_value()) {
        // TODO: merge properly instead of overwriting (matching old behavior)
        for (const auto & [k, v] : additional_context->items()) {
            inp[k] = v;
        }
    }
    if (inputs.add_generation_prompt) {
        inp["add_generation_prompt"] = true;
    }
    if (inp.contains("preserve_reasoning") && inp["preserve_reasoning"].is_boolean()) {
        bool enabled = inp["preserve_reasoning"].get<bool>();
        jinja::caps_apply_preserve_reasoning(ctx, enabled);
    }
    if (inp.contains("reasoning_effort") && inp["reasoning_effort"].is_string() && !inp["reasoning_effort"].empty()) {
        std::string reasoning_effort = inp["reasoning_effort"].get<std::string>();
        jinja::caps_apply_reasoning_effort(ctx, reasoning_effort);
    }

    jinja::global_from_json(ctx, inp, inputs.mark_input);
    if (!inputs.media_markers.empty()) {
        chat_mark_media(ctx.get_val("messages"), inputs.media_markers);
    }

    // bos/eos come from the model, not from the user
    ctx.set_val("bos_token", jinja::mk_val<jinja::value_string>(tmpl.bos_token()));
    ctx.set_val("eos_token", jinja::mk_val<jinja::value_string>(tmpl.eos_token()));

    // render
    jinja::runtime runtime(ctx);
    const jinja::value results = runtime.execute(tmpl.prog);
    auto parts = jinja::runtime::gather_string_parts(results);

    common_chat_prompt result;
    for (auto & part : parts->val_str.parts) {
        result.parts.push_back({std::move(part.val), part.mark});
    }

    // TODO: improve this later
    if (inputs.add_bos && !result.parts.empty()) {
        auto & first = result.parts.front();
        if (!first.is_input() && string_starts_with(first.text, tmpl.bos_token())) {
            first.text.erase(0, tmpl.bos_token().size());
        }
    }
    if (inputs.add_eos && !result.parts.empty()) {
        auto & last = result.parts.back();
        if (!last.is_input() && string_ends_with(last.text, tmpl.eos_token())) {
            last.text.resize(last.text.size() - tmpl.eos_token().size());
        }
    }
    return result;
}

common_chat_prompt common_chat_template_direct_apply(
    const common_chat_template & tmpl,
    const autoparser::generation_params & inputs) {
    return common_chat_template_direct_apply_impl(tmpl, inputs, std::nullopt, std::nullopt, std::nullopt);
}

std::string common_chat_template_generation_prompt_impl(
    const common_chat_template & tmpl,
    const autoparser::generation_params & inputs,
    const std::optional<json> & messages_override,
    const std::optional<json> & tools_override,
    const std::optional<json> & additional_context) {

    autoparser::generation_params params = inputs;
    params.add_generation_prompt = false;
    params.continue_final_message = COMMON_CHAT_CONTINUATION_NONE;
    std::string no_gen_prompt    = common_chat_template_direct_apply_impl(tmpl, params, messages_override, tools_override, additional_context).str();
    params.add_generation_prompt = true;
    std::string gen_prompt       = common_chat_template_direct_apply_impl(tmpl, params, messages_override, tools_override, additional_context).str();

    size_t prefix_len = 0;
    size_t min_size = std::min(no_gen_prompt.size(), gen_prompt.size());
    while (prefix_len < min_size && no_gen_prompt[prefix_len] == gen_prompt[prefix_len]) {
        prefix_len++;
    }
    return gen_prompt.substr(prefix_len);
}

std::string common_chat_template_generation_prompt(
    const common_chat_template & tmpl,
    const autoparser::generation_params & inputs) {
    return common_chat_template_generation_prompt_impl(tmpl, inputs, std::nullopt, std::nullopt, std::nullopt);
}

namespace workaround {

static void map_developer_role_to_system(json & messages) {
    for (auto & message : messages) {
        if (message.contains("role")) {
            if (message["role"] == "developer") {
                message["role"] = "system";
            }
        }
    }
}


// if first message is system and template does not support it, merge it with next message
static void system_message_not_supported(json & messages) {
    if (!messages.empty() && messages.front().at("role") == "system") {
        if (messages.size() > 1) {
            LOG_DBG("Merging system prompt into next message\n");
            auto & first_msg = messages.front();
            auto & second_msg = messages[1];
            second_msg["content"] = first_msg.at("content").get<std::string>()
                + "\n" + second_msg.at("content").get<std::string>();
            messages.erase(0);
        } else {
            LOG_WRN("Removing system prompt due to template not supporting system role\n");
            messages.erase(0);
        }
    }
}

static void requires_non_null_content(json & messages) {
    GGML_ASSERT(messages.is_array());
    for (auto & message : messages) {
        if (message.contains("tool_calls") && !message.contains("content")) {
            message["content"] = "";
        }
    }
}

static void func_args_not_string(json & messages) {
    GGML_ASSERT(messages.is_array());
    for (auto & message : messages) {
        if (message.contains("tool_calls")) {
            for (auto & tool_call : message["tool_calls"]) {
                if (tool_call.contains("function") && tool_call["function"].contains("arguments")) {
                    auto & args = tool_call["function"]["arguments"];
                    if (args.is_string()) {
                        try {
                            args = json::parse(args.get<std::string>());
                        } catch (const std::exception & e) {
                            throw std::runtime_error("Failed to parse tool call arguments as JSON: " + std::string(e.what()));
                        }
                    }
                }
            }
        }
    }
}

// Trim leading/trailing whitespace from message contents before rendering. This
// has to run on the messages (not on the rendered JSON) because templates with
// string-only content caps concatenate typed content parts into a single string
// during rendering, after which the per-part whitespace can no longer be reached.
// Both the plain string content and the text of typed content parts are trimmed.
static void trim_all_content(std::vector<common_chat_msg> & messages) {
    for (auto & message : messages) {
        message.content           = trim_whitespace(message.content);
        message.reasoning_content = trim_whitespace(message.reasoning_content);
        for (auto & part : message.content_parts) {
            if (part.type == "text") {
                part.text = trim_whitespace(part.text);
            }
        }
    }
}

}

static json common_chat_extra_context() {
    json ctx = json::object();
    std::chrono::system_clock::time_point now = std::chrono::system_clock::now();
    std::string datetime_str = format_time(now, "%b %d %Y");
    std::string date_str = format_time(now, "%d %b %Y");
    ctx["datetime"] = datetime_str;
    ctx["date_string"] = date_str;
    return ctx;
}

static common_chat_params common_chat_params_init_lfm2_tokens(const common_chat_template & tmpl, const autoparser::generation_params & inputs) {
    return common_chat_params_init_lfm2(tmpl, inputs, /* tool_list_tokens = */ true);
}

static common_chat_params common_chat_params_init_lfm2_5(const common_chat_template & tmpl, const autoparser::generation_params & inputs) {
    return common_chat_params_init_lfm2(tmpl, inputs, /* tool_list_tokens = */ false);
}

// Pick the dedicated handler for a template from its source, or null for the autoparser.
// Order matters: the first match wins, and later checks assume the earlier ones did not match.
static common_chat_params_init_fn common_chat_template_detect_params_init(const std::string & src) {
    if (src.find("You are Apertus 1.5 Omni") != std::string::npos &&
        src.find("<|inner_prefix|>") != std::string::npos &&
        src.find("<|tools_prefix|>") != std::string::npos) {
        LOG_DBG("Using specialized template: Apertus 1.5\n");
        return common_chat_params_init_apertus_1_5;
    }

    // Ministral/Mistral Large 3 - uses special reasoning structure fixes, can't use autoparser
    // Note: Mistral Small 3.2 uses [CALL_ID] which Ministral doesn't have, so we can distinguish them
    if (src.find("[SYSTEM_PROMPT]") != std::string::npos && src.find("[TOOL_CALLS]") != std::string::npos &&
        src.find("[ARGS]") != std::string::npos && src.find("[CALL_ID]") == std::string::npos) {
        LOG_DBG("Using specialized template: Ministral/Magistral Large 3\n");
        return common_chat_params_init_ministral_3;
    }

    // LLM-jp-4.1 - GPT-OSS dialect (spaces after special tokens, <|end|>-separated parallel calls)
    if (src.find("chat_format=llm-jp-harmony-v1") != std::string::npos) {
        LOG_DBG("Using specialized template: LLM-jp Harmony v1\n");
        return common_chat_params_init_llm_jp_harmony;
    }

    // Harmony XML tool calls, checked before the GPT-OSS JSON calls
    if (src.find("<|channel|>") != std::string::npos && src.find("<|constrain|>xml") != std::string::npos &&
        src.find("rfl:parameter") != std::string::npos) {
        LOG_DBG("Using specialized template: Harmony XML\n");
        return common_chat_params_init_harmony_xml;
    }

    // GPT-OSS - has unique channel-based structure that needs dedicated handler
    if (src.find("<|channel|>") != std::string::npos) {
        LOG_DBG("Using specialized template: GPT-OSS\n");
        return common_chat_params_init_gpt_oss;
    }

    // Muse Spark shares the Muse recipient protocol and adds a commentary recipient.
    if (src.find("to=commentary") != std::string::npos && src.find("<|eom|>") != std::string::npos) {
        LOG_DBG("Using specialized template: Muse Spark\n");
        return common_chat_params_init_muse_spark;
    }

    // Muse Glimmer format using " to=<recipient>" recipients and <|eom|>/<|eot|> message terminators.
    if (src.find("<atem:function_calls>") != std::string::npos && src.find("<|eom|>") != std::string::npos) {
        LOG_DBG("Using specialized template: Muse Glimmer\n");
        return common_chat_params_init_muse_glimmer;
    }

    // Olala: <|channel_start|>{analysis,final,tools}<|content|>...<|channel_end|>, XML tool calls with JSON arguments
    if (src.find("<|channel_start|>") != std::string::npos && src.find("<toolcalls>") != std::string::npos) {
        LOG_DBG("Using specialized template: Olala\n");
        return common_chat_params_init_olala;
    }

    // Functionary v3.2 - uses recipient-based format with >>>recipient\n{content}
    // Detection: template has ">>>all" for content and ">>>" prefix for tool calls
    if (src.find(">>>all") != std::string::npos && src.find(">>>${recipient}") != std::string::npos) {
        LOG_DBG("Using specialized template: Functionary v3.2\n");
        return common_chat_params_init_functionary_v3_2;
    }

    // Kimi K2 Thinking - uses unique tool call ID format: functions.<name>:<index>
    // Detection: template has "<|tool_calls_section_begin|>" and "functions." prefix in tool call IDs
    if (src.find("<|tool_calls_section_begin|>") != std::string::npos &&
        src.find("<|tool_call_begin|>") != std::string::npos) {
        LOG_DBG("Using specialized template: Kimi K2 Thinking\n");
        return common_chat_params_init_kimi_k2;
    }

    // Kimi K3 - the <|open|>/<|close|>/<|end_of_msg|> markers are unique to it
    if (src.find("<|open|>") != std::string::npos && src.find("<|close|>") != std::string::npos &&
        src.find("<|end_of_msg|>") != std::string::npos) {
        LOG_DBG("Using specialized template: Kimi K3\n");
        return common_chat_params_init_kimi_k3;
    }

    // K2 Horizon - <|ifm|im_start|> turns, <ifm|think*> reasoning picked by reasoning_effort and
    // <ifm|tool_calls> sections; the three think tag pairs defeat the autoparser's reasoning detection
    if (src.find("<|ifm|im_start|>") != std::string::npos &&
        src.find("<ifm|tool_calls>") != std::string::npos) {
        LOG_DBG("Using specialized template: K2 Horizon\n");
        return common_chat_params_init_k2_horizon;
    }

    // Ling 3.0 / Bailing V3 - <role>X</role> sections with <arg_key>/<arg_value> tagged
    // tool calls. <role> sections are unique to this family among the tagged-arg templates.
    if (src.find("<role>ASSISTANT</role>") != std::string::npos &&
        src.find("<arg_key>") != std::string::npos) {
        LOG_DBG("Using specialized template: Ling 3.0 (Bailing V3)\n");
        return common_chat_params_init_ling3;
    }

    // Cohere2 MoE / North Code - marker-wrapped format with <|START_TEXT|> content and
    // <|START_ACTION|> JSON tool calls. <|START_TEXT|> is unique to this template (the older
    // Command-R templates use <|START_RESPONSE|>).
    if (src.find("<|START_TEXT|>") != std::string::npos &&
        src.find("<|START_ACTION|>") != std::string::npos) {
        LOG_DBG("Using specialized template: Cohere2 MoE\n");
        return common_chat_params_init_cohere2moe;
    }

    if (is_lfm2_template(src)) {
        LOG_DBG("Using specialized template: LFM2\n");
        return common_chat_params_init_lfm2_tokens;
    }

    // LFM2.5 format detection: template uses plain "List of tools: [...]" with no special tokens
    if (src.find("List of tools: ") != std::string::npos &&
        src.find("<|tool_list_start|>") == std::string::npos) {
        LOG_DBG("Using specialized template: LFM2.5\n");
        return common_chat_params_init_lfm2_5;
    }

    // GigaChatV3 format detection
    if (src.find("<|role_sep|>") != std::string::npos &&
        src.find("<|message_sep|>") != std::string::npos &&
        src.find("<|function_call|>") == std::string::npos) {
        LOG_DBG("Using specialized template: GigaChatV3\n");
        return common_chat_params_init_gigachat_v3;
    }

    // MiniMax-M3: the namespace token "]<]minimax[>[" collides with the autoparser's
    // markup delimiters, so detect the template and use a dedicated parser.
    if (src.find("]<]minimax[>[") != std::string::npos &&
        src.find("<tool_call>") != std::string::npos &&
        src.find("<invoke name=") != std::string::npos) {
        LOG_DBG("Using specialized template: MiniMax-M3\n");
        return common_chat_params_init_minimax_m3;
    }

    // DeepSeek V3.2/V4 format detection: template defines dsml_token and uses it for tool calls.
    // The template source contains the token as a variable assignment, not as a literal in markup.
    // V3.2 names the tool call block "function_calls", V4 names it "tool_calls".
    // V4.1 tag names have a leading space and its template does not name the dsml_token variable.
    if ((src.find("dsml_token") != std::string::npos &&
         src.find("DSML") != std::string::npos &&
         (src.find("function_calls") != std::string::npos ||
          src.find("tool_calls") != std::string::npos)) ||
        src.find("｜DSML｜ calls>") != std::string::npos) {
        LOG_DBG("Using specialized template: DeepSeek V3.2/V4/V4.1\n");
        return common_chat_params_init_deepseek_v3_2;
    }

    // Gemma4 format detection
    if (src.find("'<|tool_call>call:'") != std::string::npos) {
        LOG_DBG("Using specialized template: Gemma4\n");
        return common_chat_params_init_gemma4;
    }

    // MiniCPM5 - XML tool calls with <function name="..."><param name="...">...</param></function>
    if (src.find("Tool usage guidelines:") != std::string::npos &&
        src.find("<function name=\"") != std::string::npos &&
        src.find("<param name=\"") != std::string::npos) {
        LOG_DBG("Using specialized template: MiniCPM5\n");
        return common_chat_params_init_minicpm5;
    }

    // TranslateGemma - user content must follow a custom schema with language codes
    if (src.find("[source_lang_code]") != std::string::npos &&
        src.find("[target_lang_code]") != std::string::npos) {
        LOG_DBG("Using specialized template: TranslateGemma\n");
        return common_chat_params_init_translate_gemma;
    }

    // Qwen3-Coder XML tool calls, also used by Nemotron Nano 3, Qwen3.5 and StepFun-3.5-Flash
    if (src.find("<tool_call>") != std::string::npos &&
        src.find("<function=") != std::string::npos &&
        src.find("<parameter=") != std::string::npos &&
        // Exclude models that don't use \n between tags
        src.find("'<tool_call><function=' ~ tool_call.name ~ '>'") == std::string::npos) {
        LOG_DBG("Using specialized template: Qwen3-Coder\n");
        return common_chat_params_init_qwen3_coder;
    }

    // Inkling 1 and 2
    if (is_inkling_template(src)) {
        LOG_DBG("Using specialized template: Inkling\n");
        return common_chat_params_init_inkling;
    }

    return nullptr;
}

common_chat_template::common_chat_template(const std::string & src, const std::string & bos_token, const std::string & eos_token) {
    jinja::lexer lexer;
    auto lexer_res = lexer.tokenize(src);
    this->prog = jinja::parse_from_tokens(lexer_res);

    this->src = lexer_res.source;
    this->bos_tok = bos_token;
    this->eos_tok = eos_token;

    this->caps = jinja::caps_get(prog);
    // LOG_INF("%s: caps:\n%s\n", __func__, this->caps.to_string().c_str());

    this->params_init = common_chat_template_detect_params_init(this->src);
    if (this->params_init) {
        return;
    }

    // The analysis depends only on the template, so run it once here instead of on every apply.
    // A failure is kept for apply to report, so a bad template still loads like it did before.
    try {
        analysis = std::make_unique<autoparser::autoparser>();
        analysis->analyze_template(*this);
    } catch (const std::exception & e) {
        analysis.reset();
        analysis_error = e.what();
    }
}

common_chat_template::~common_chat_template() = default;
common_chat_template::common_chat_template(common_chat_template &&) = default;
common_chat_template & common_chat_template::operator=(common_chat_template &&) = default;

std::optional<common_chat_params> common_chat_try_specialized_template(
        const common_chat_template &          tmpl,
        const autoparser::generation_params & params) {
    if (!tmpl.params_init) {
        return std::nullopt;
    }
    return tmpl.params_init(tmpl, params);
}

static common_chat_params common_chat_templates_apply_jinja(const struct common_chat_templates *        tmpls,
                                                            const struct common_chat_templates_inputs & inputs) {
    autoparser::generation_params params;
    params.tools = common_chat_tools_to_json_oaicompat(inputs.tools);
    const auto & tmpl =
        params.tools.is_array() && tmpls->template_tool_use ? *tmpls->template_tool_use : *tmpls->template_default;
    const auto & src             = tmpl.source();
    const auto & caps            = tmpl.original_caps();
    std::vector<common_chat_msg>        trimmed_messages;
    const std::vector<common_chat_msg> * messages_to_render = &inputs.messages;
    if (src.find("You have access to the following functions in JSONSchema format") != std::string::npos) {
        // StepFun: trim message contents (including typed content parts) before rendering,
        // otherwise leftover whitespace drives the model into reasoning loops (issue #24181)
        trimmed_messages   = inputs.messages;
        workaround::trim_all_content(trimmed_messages);
        messages_to_render = &trimmed_messages;
    }
    params.media_markers = chat_collect_media_markers(*messages_to_render);
    params.messages              = src.find("｜DSML｜ calls>") != std::string::npos ?
                                       render_message_to_json_deepseek_v4_1(*messages_to_render, tmpl.original_caps()) :
                                       render_message_to_json(*messages_to_render, tmpl.original_caps());
    params.tool_choice           = inputs.tool_choice;
    params.reasoning_format      = inputs.reasoning_format;
    params.enable_thinking       = inputs.enable_thinking;
    params.grammar               = inputs.grammar;
    params.now                   = inputs.now;
    params.add_generation_prompt = inputs.add_generation_prompt;
    params.add_bos               = tmpls->add_bos;
    params.add_eos               = tmpls->add_eos;
    params.specials              = tmpls->specials;

    params.continue_final_message = inputs.continue_final_message;
    if (params.continue_final_message != COMMON_CHAT_CONTINUATION_NONE) {
        params.add_generation_prompt = false;

        if (!inputs.messages.empty()) {
            // Render messages[:-1] and store continuation message separately
            params.continue_msg = inputs.messages.back();
            params.messages.erase(params.messages.size() - 1);
        }

        if (params.continue_final_message == COMMON_CHAT_CONTINUATION_AUTO && !inputs.messages.empty()) {
            // Resolve based on message content
            params.continue_final_message = COMMON_CHAT_CONTINUATION_CONTENT;
            if (!params.continue_msg.reasoning_content.empty() &&
                params.continue_msg.content.empty() &&
                params.continue_msg.content_parts.empty()) {
                params.continue_final_message = COMMON_CHAT_CONTINUATION_REASONING;
            }
        }
    }

    if (src.find("<|channel|>") == std::string::npos) {
        // map developer to system for all models except for GPT-OSS
        workaround::map_developer_role_to_system(params.messages);
    }

    if (!tmpl.original_caps().supports_system_role) {
        workaround::system_message_not_supported(params.messages);
    }

    if (tmpl.original_caps().supports_tool_calls) {
        // some templates will require the content field in tool call messages
        // to still be non-null, this puts an empty string everywhere where the
        // content field is null
        workaround::requires_non_null_content(params.messages);
    }

    if (tmpl.original_caps().supports_object_arguments) {
        workaround::func_args_not_string(params.messages);
    }

    params.extra_context = common_chat_extra_context();
    for (auto el : inputs.chat_template_kwargs) {
        params.extra_context[el.first] = json::parse(el.second);
    }

    if (!inputs.json_schema.empty()) {
        params.json_schema = json::parse(inputs.json_schema);
    }

    params.parallel_tool_calls = inputs.parallel_tool_calls;

    if (params.tools.is_array()) {
        if (params.tool_choice != COMMON_CHAT_TOOL_CHOICE_NONE && !params.grammar.empty()) {
            throw std::runtime_error("Cannot specify grammar with tools");
        }
        if (caps.supports_tool_calls && !caps.supports_tools) {
            LOG_WRN(
                "Template supports tool calls but does not natively describe tools. The fallback behaviour used may "
                "produce bad results, inspect prompt w/ --verbose & consider overriding the template.\n");
        }
    }

    if (inputs.force_pure_content) {
        LOG_WRN("Forcing pure content template, will not render reasoning or tools separately.");
        // Create the result structure
        common_chat_params data;
        auto params_copy               = params;
        params_copy.reasoning_format   = COMMON_REASONING_FORMAT_NONE;
        data.prompt                    = common_chat_template_direct_apply_impl(tmpl, params_copy);
        data.generation_prompt         = common_chat_template_generation_prompt_impl(tmpl, params);
        data.format                    = COMMON_CHAT_FORMAT_PEG_NATIVE;
        data.parser                    = build_chat_peg_parser([&data](common_chat_peg_builder &p) {
            return p.literal(data.generation_prompt) << p.content(p.rest());
        });
        return data;
    }

    if (auto result = common_chat_try_specialized_template(tmpl, params)) {
        return *result;
    }

    if (!tmpl.analysis) {
        throw std::invalid_argument("Unable to generate parser for this template. Automatic parser generation failed: " + tmpl.analysis_error);
    }

    try {
        LOG_DBG("%s: using differential autoparser\n", __func__);
        const auto & autoparser = *tmpl.analysis;
        auto auto_params = autoparser::peg_generator::generate_parser(tmpl, params, autoparser);

        common_chat_msg_delimiters delimiters;
        if (!autoparser.assistant_start.empty()) {
            delimiters.add(COMMON_CHAT_ROLE_ASSISTANT, autoparser.assistant_start);
        }
        if (!autoparser.user_start.empty()) {
            delimiters.add(COMMON_CHAT_ROLE_USER, autoparser.user_start);
        }

        auto_params.message_delimiters = std::move(delimiters);

        auto_params.supports_thinking = autoparser.reasoning.mode != autoparser::reasoning_mode::NONE;
        if (auto_params.supports_thinking) {
            auto_params.thinking_start_tag = trim_whitespace(autoparser.reasoning.start);
            auto end_tag = trim_whitespace(autoparser.reasoning.end);
            if (!end_tag.empty()) {
                auto_params.thinking_end_tags = {std::move(end_tag)};
            }
        }
        const auto & arena = auto_params.parser;
        LOG_DBG("%s: generated parser:\n%s\n\nparser generation prompt: %s\n", __func__, arena.dump(arena.root()).c_str(), auto_params.generation_prompt.c_str());
        return auto_params;
    } catch (const std::exception & e) {
        throw std::invalid_argument(std::string("Unable to generate parser for this template. Automatic parser generation failed: ") + e.what());
    }
}

// Legacy template route (adhoc C++ implementation of known templates), forward to llama_chat_apply_template.
static common_chat_params common_chat_templates_apply_legacy(const struct common_chat_templates *        tmpls,
                                                             const struct common_chat_templates_inputs & inputs) {
    size_t                          alloc_size = 0;
    std::vector<llama_chat_message> chat;
    std::vector<std::string>        contents;

    const std::vector<std::string> media_markers = chat_collect_media_markers(inputs.messages);

    for (const auto & msg : inputs.messages) {
        auto content = msg.content;
        for (const auto & part : msg.content_parts) {
            if (part.type != "text" && part.type != "media_marker") {
                LOG_WRN("Ignoring non-text content part: %s\n", part.type.c_str());
                continue;
            }
            if (!content.empty()) {
                content += "\n";
                ;
            }
            content += part.text;
        }
        contents.emplace_back(std::move(content));
    }
    for (size_t i = 0; i < contents.size(); ++i) {
        const auto & msg     = inputs.messages[i];
        const auto & content = contents[i];
        chat.push_back({ msg.role.c_str(), content.c_str() });
        size_t msg_size = msg.role.size() + content.size();
        alloc_size += msg_size + (msg_size / 4);  // == msg_size * 1.25 but avoiding float ops
    }

    std::vector<char> buf(alloc_size);

    // run the first time to get the total output length
    const auto & src = tmpls->template_default->source();
    int32_t      res = llama_chat_apply_template(src.c_str(), chat.data(), chat.size(), inputs.add_generation_prompt,
                                                 buf.data(), buf.size());

    // error: chat template is not supported
    if (res < 0) {
        // if the custom "tmpl" is not supported, we throw an error
        // this is a bit redundant (for good), since we're not sure if user validated the custom template with llama_chat_verify_template()
        throw std::runtime_error("this custom template is not supported, try using --jinja");
    }

    // if it turns out that our buffer is too small, we resize it
    if ((size_t) res > buf.size()) {
        buf.resize(res);
        res = llama_chat_apply_template(src.c_str(), chat.data(), chat.size(), inputs.add_generation_prompt, buf.data(),
                                        buf.size());
    }

    // for safety, we check the result again
    if (res < 0 || (size_t) res > buf.size()) {
        throw std::runtime_error("failed to apply chat template, try using --jinja");
    }

    common_chat_params params;
    if (media_markers.empty()) {
        params.prompt = common_chat_prompt(std::string(buf.data(), res));
    } else {
        chat_split_media_markers(std::string(buf.data(), res), 0, media_markers, [&](std::string text, uint32_t mark) {
            params.prompt.parts.push_back({ std::move(text), mark });
        });
    }
    if (!inputs.json_schema.empty()) {
        params.grammar = json_schema_to_grammar(json::parse(inputs.json_schema));
    } else {
        params.grammar = inputs.grammar;
    }
    return params;
}

// the parsers append the continued message to the prompt as part of generation_prompt, with mark 0
// mark its reasoning and content as input again
static void chat_mark_continuation(common_chat_prompt & prompt, const std::string & generation_prompt, const common_chat_msg & msg) {
    if (prompt.parts.empty() || generation_prompt.empty()) {
        return;
    }
    auto & last = prompt.parts.back();
    if (last.mark != 0 || !string_ends_with(last.text, generation_prompt)) {
        return;
    }

    // find the spans from the end: [tmpl] reasoning [tmpl] content [tmpl]
    struct span {
        size_t pos;
        size_t len;
    };
    std::deque<span> spans;
    size_t end = generation_prompt.size();
    for (const std::string & text : { msg.render_content(), msg.reasoning_content }) {
        if (text.empty() || end < text.size()) {
            continue;
        }
        const size_t pos = generation_prompt.rfind(text, end - text.size());
        if (pos != std::string::npos) {
            spans.push_front({ pos, text.size() });
            end = pos;
        }
    }
    if (spans.empty()) {
        return;
    }

    last.text.resize(last.text.size() - generation_prompt.size());
    if (last.text.empty()) {
        prompt.parts.pop_back();
    }
    size_t start = 0;
    for (const auto & s : spans) {
        prompt.append(generation_prompt.substr(start, s.pos - start));
        prompt.append(generation_prompt.substr(s.pos, s.len), COMMON_CHAT_MARK_INPUT);
        start = s.pos + s.len;
    }
    prompt.append(generation_prompt.substr(start));
}

common_chat_params common_chat_templates_apply(const struct common_chat_templates *        tmpls,
                                               const struct common_chat_templates_inputs & inputs) {
    GGML_ASSERT(tmpls != nullptr);
    if (!inputs.use_jinja) {
        return common_chat_templates_apply_legacy(tmpls, inputs);
    }
    auto params = common_chat_templates_apply_jinja(tmpls, inputs);
    if (inputs.continue_final_message != COMMON_CHAT_CONTINUATION_NONE && !inputs.messages.empty()) {
        chat_mark_continuation(params.prompt, params.generation_prompt, inputs.messages.back());
    }
    return params;
}

std::string common_chat_prompt::str() const {
    if (parts.size() == 1) {
        return parts[0].text;
    }
    size_t len = 0;
    for (const auto & part : parts) {
        len += part.text.size();
    }
    std::string out;
    out.reserve(len);
    for (const auto & part : parts) {
        out += part.text;
    }
    return out;
}

void common_chat_prompt::append(const std::string & text, uint32_t mark) {
    if (text.empty()) {
        return;
    }
    if (!parts.empty() && parts.back().mark == mark) {
        parts.back().text += text;
    } else {
        parts.push_back({text, mark});
    }
}

void common_chat_prompt::replace_last(const std::string & from, const std::string & to) {
    for (auto it = parts.rbegin(); it != parts.rend(); ++it) {
        if (it->is_input()) {
            continue;
        }
        size_t pos = it->text.rfind(from);
        if (pos != std::string::npos) {
            it->text.replace(pos, from.size(), to);
            return;
        }
    }
}

void common_chat_input::append(const std::string & piece, llama_token token) {
    if (piece.empty()) {
        return;
    }
    tokens.push_back(token);
    tokens.resize(tokens.size() + piece.size() - 1, LLAMA_TOKEN_NULL);
    text += piece;
}

void common_chat_input::append(const common_chat_input & chunk) {
    tokens.insert(tokens.end(), chunk.tokens.begin(), chunk.tokens.end());
    text += chunk.text;
}

void common_chat_input::truncate(size_t pos) {
    if (pos < text.size()) {
        text.erase(pos);
        tokens.resize(pos);
    }
}

common_chat_input common_chat_input::substr(size_t pos, size_t n) const {
    common_chat_input out;
    out.text = text.substr(pos, n);
    out.tokens.assign(tokens.begin() + pos, tokens.begin() + pos + out.size());
    return out;
}

void common_chat_input::prepend(const std::string & prefix) {
    tokens.insert(tokens.begin(), prefix.size(), LLAMA_TOKEN_NULL);
    text = prefix + text;
}

void common_chat_input::prepend(const common_chat_input & prefix) {
    tokens.insert(tokens.begin(), prefix.tokens.begin(), prefix.tokens.end());
    text = prefix.text + text;
}

common_chat_input common_chat_input_tokenize(const llama_vocab * vocab, const std::string & text) {
    common_chat_input input;
    auto tokens = common_tokenize(vocab, text, false, true);
    for (size_t i = 0; i < tokens.size(); i++) {
        std::string piece = common_token_to_piece(vocab, tokens[i], true);
        if (i == 0 && std::isspace(piece[0]) && !std::isspace(text[0])) {
            // Some tokenizers will add a space before the first special token, need to exclude
            continue;
        }
        input.append(piece, tokens[i]);
    }
    if (input.text != text) {
        // the pieces do not give back the same text, keep the text without tokens
        LOG_WRN("%s: token pieces do not match the text, parsing without token ids\n", __func__);
        return common_chat_input(text);
    }
    return input;
}

common_chat_msg common_chat_parse(const common_chat_input &         input,
                                  bool                              is_partial,
                                  const common_chat_parser_params & params) {
    return common_chat_peg_parse(params.parser, input, is_partial, params);
}

common_chat_msg common_chat_peg_parse(const common_peg_arena &          src_parser,
                                      const common_chat_input &         input,
                                      bool                              is_partial,
                                      const common_chat_parser_params & params) {
    // both branches must be lvalues, a temporary here would copy the arena on every call
    static const common_peg_arena content_only =
        build_chat_peg_parser([](common_chat_peg_builder & p) { return p.content(p.rest()) + p.end(); });
    const common_peg_arena & parser = src_parser.empty() ? content_only : src_parser;

    if (src_parser.empty()) {
        LOG_DBG("No parser definition detected, assuming pure content parser.");
    }

    common_chat_input effective_input = input;
    effective_input.prepend(params.generation_prompt);

    //LOG_DBG("Parsing PEG input with format %s: %s\n", common_chat_format_name(params.format), effective_input.text.c_str());

    common_peg_parse_flags flags = COMMON_PEG_PARSE_FLAG_LENIENT;
    if (!is_partial) {
        flags |= COMMON_PEG_PARSE_FLAG_COMPLETE;
    }
    if (params.debug) {
        flags |= COMMON_PEG_PARSE_FLAG_DEBUG;
    }

    common_peg_parse_context ctx(std::move(effective_input.text), std::move(effective_input.tokens), flags);
    auto result = parser.parse(ctx);

    if (result.fail()) {
        // During partial parsing, return partial results if any AST nodes were captured
        // This allows streaming to work correctly for formats like FUNC_MARKDOWN_CODE_BLOCK
        if (is_partial && result.end > 0) {
            // Try to extract any partial results from what was successfully parsed
            common_chat_msg msg;
            msg.role = "assistant";
            std::unique_ptr<common_chat_peg_mapper> mapper;
            if (params.format == COMMON_CHAT_FORMAT_PEG_GEMMA4) {
                mapper = std::make_unique<common_chat_peg_gemma4_mapper>(msg);
            } else if (params.format == COMMON_CHAT_FORMAT_PEG_MINIMAX_M3) {
                mapper = std::make_unique<common_chat_peg_minimax_m3_mapper>(msg);
            } else {
                mapper = std::make_unique<common_chat_peg_mapper>(msg);
            }
            mapper->from_ast(ctx.ast, result);

            if (ctx.is_debug()) {
                fprintf(stderr, "\nAST for partial parse (fail):\n%s\n", ctx.ast.dump().c_str());
                fflush(stderr);
            }
            return msg;
        }
        LOG_WRN("%s: unparsed %s output: %s\n", __func__, common_chat_format_name(params.format), ctx.input.substr(result.end).c_str());
        LOG_DBG("%s: full %s output triggering error:\n=== BEGIN ===\n%s\n=== END ===\n", __func__, common_chat_format_name(params.format), ctx.input.c_str());
        throw std::runtime_error(std::string("The model produced output that does not match the expected ") + common_chat_format_name(params.format) + " format");
    }

    common_chat_msg msg;
    msg.role = "assistant";

    std::unique_ptr<common_chat_peg_mapper> mapper;
    if (params.format == COMMON_CHAT_FORMAT_PEG_GEMMA4) {
        mapper = std::make_unique<common_chat_peg_gemma4_mapper>(msg);
    } else if (params.format == COMMON_CHAT_FORMAT_PEG_MINIMAX_M3) {
        mapper = std::make_unique<common_chat_peg_minimax_m3_mapper>(msg);
    } else {
        mapper = std::make_unique<common_chat_peg_mapper>(msg);
    }
    mapper->from_ast(ctx.ast, result);

    if (ctx.is_debug()) {
        fprintf(stderr, "\nAST for %s parse:\n%s\n", is_partial ? "partial" : "full", ctx.ast.dump().c_str());
        fflush(stderr);
    }

    if (!is_partial) {
        LOG_DBG("Parsed message: %s\n", common_chat_msgs_to_json_oaicompat({ msg }).at(0).dump().c_str());
    }
    return msg;
}

common_chat_session::common_chat_session(const common_chat_templates *        tmpls,
                                         const llama_vocab *                  vocab,
                                         const common_chat_templates_inputs & inputs,
                                         const common_chat_session_params &   params) {
    auto applied = common_chat_templates_apply(tmpls, inputs);

    templated    = true;
    prompt_parts = std::move(applied.prompt);
    result.role  = "assistant";

    grammar_text           = std::move(applied.grammar);
    grammar_lazy           = applied.grammar_lazy;
    stops                  = std::move(applied.additional_stops);
    generation_prompt_text = applied.generation_prompt;
    thinking_start         = std::move(applied.thinking_start_tag);
    thinking_ends          = std::move(applied.thinking_end_tags);
    media_marker_text      = params.media_marker;

    parser_params.format            = applied.format;
    parser_params.debug             = params.debug;
    parser_params.parser            = std::move(applied.parser);

    if (vocab) {
        parser_params.generation_prompt = common_chat_input_tokenize(vocab, applied.generation_prompt);
    } else if (params.tokenize) {
        parser_params.generation_prompt = params.tokenize(applied.generation_prompt);
    } else {
        parser_params.generation_prompt = common_chat_input(applied.generation_prompt);
    }

    delimiters = std::move(applied.message_delimiters);

    if (vocab) {
        common_params_sampling resolved;
        resolved.grammar_lazy = applied.grammar_lazy;
        common_sampling_add_preserved_tokens(resolved, vocab, applied.preserved_tokens);
        common_sampling_add_grammar_triggers(resolved, vocab, std::move(applied.grammar_triggers));
        preserved_tokens = std::move(resolved.preserved_tokens);
        grammar_triggers = std::move(resolved.grammar_triggers);

        delimiters.tokenize(vocab);
    } else {
        grammar_triggers = std::move(applied.grammar_triggers);
    }

    if (inputs.continue_final_message != COMMON_CHAT_CONTINUATION_NONE && !params.echo) {
        // start from the prefill so it is not emitted as part of the first delta
        result = common_chat_parse(input, true, parser_params);
    }
}

void common_chat_session::apply_sampling(common_params_sampling & sampling) const {
    if (!templated) {
        return;
    }
    if (!grammar_text.empty()) {
        sampling.grammar = {COMMON_GRAMMAR_TYPE_TOOL_CALLS, grammar_text};
    } else if (sampling.grammar.type == COMMON_GRAMMAR_TYPE_OUTPUT_FORMAT) {
        // drop the schema grammar when the template does not use it, since it would reject the generation prompt
        sampling.grammar = {};
    }
    sampling.grammar_lazy      = grammar_lazy;
    sampling.generation_prompt = generation_prompt_text;
    sampling.preserved_tokens.insert(preserved_tokens.begin(), preserved_tokens.end());
    sampling.grammar_triggers.insert(sampling.grammar_triggers.end(), grammar_triggers.begin(), grammar_triggers.end());
}

const common_chat_msg & common_chat_session::feed(const common_chat_input & chunk) {
    GGML_ASSERT(!finished && "feed() after finish()");
    input.append(chunk);
    auto msg = common_chat_parse(input, true, parser_params);
    if (!msg.empty()) {
        result = std::move(msg);
    }
    return result;
}

const common_chat_msg & common_chat_session::finish(const common_chat_input & chunk) {
    GGML_ASSERT(!finished && "finish() called twice");
    finished = true;
    input.append(chunk);
    auto msg = common_chat_parse(input, false, parser_params);
    if (!msg.empty()) {
        result = std::move(msg);
    }
    return result;
}

common_json common_chat_templates_get_caps(const common_chat_templates * chat_templates) {
    GGML_ASSERT(chat_templates != nullptr);
    GGML_ASSERT(chat_templates->template_default != nullptr);
    // take the more expressive template when available
    const auto & caps = chat_templates->template_tool_use != nullptr ? chat_templates->template_tool_use->caps
                                                                      : chat_templates->template_default->caps;
    common_json result = caps.to_map();
    result["reasoning_effort_levels"] = caps.reasoning_effort_levels;
    result["reasoning_effort_rejected"] = caps.reasoning_effort_rejected;
    return result;
}
