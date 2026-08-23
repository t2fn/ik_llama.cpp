#pragma warning(disable : 4996)
#include "server-context.h"
#include "server-common.h"
#include "server-chat.h"
#include "server-cors-proxy.h"
#include "chat.h"

#include "common.h"
#include "speculative.h"
#include "mtmd.h"
#include "sampling.h"
#include "llama.h"
#include "llama-vocab.h"
#include <execinfo.h>  // for backtrace()
#include <fstream>


// mime type for sending response
#define MIMETYPE_JSON "application/json; charset=utf-8"


#ifndef NDEBUG
// crash the server in debug mode, otherwise send an http 500 error
#define CPPHTTPLIB_NO_EXCEPTIONS 1
#endif

#include <nlohmann/json.hpp>
#include "index.html.gz.hpp"
#include "index_llamacpp.html.gz.hpp"
#include "loading.html.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <set>
#include <mutex>
#include <thread>
#include <signal.h>
#include <memory>
#include <random>
#include <algorithm>
#include <src/llama-impl.h>
#ifdef SQLITE3_MODERN_CPP_SUPPORT
#include <sqlite_modern_cpp.h>

struct DatabaseHandle {
    sqlite::database db;

    DatabaseHandle(const std::string& path) : db(path) {
        db << "CREATE TABLE IF NOT EXISTS sessions (key TEXT PRIMARY KEY, data TEXT)";
        db << "CREATE TABLE IF NOT EXISTS templates (key TEXT PRIMARY KEY, data TEXT)";
        db << "CREATE TABLE IF NOT EXISTS names (key TEXT PRIMARY KEY, data TEXT)";
    }
};
#endif

using json = nlohmann::ordered_json;
namespace fs = std::filesystem;
constexpr int HTTP_POLLING_SECONDS = 1;

bool server_verbose = false;
bool server_log_json = true;


enum server_state {
    SERVER_STATE_LOADING_MODEL,  // Server is starting up, model not fully loaded yet
    SERVER_STATE_READY,          // Server is ready and model is loaded
    SERVER_STATE_ERROR           // An error occurred, load_model failed
};


static inline std::string stop_type_to_str(stop_type type) {
    switch (type) {
    case STOP_TYPE_EOS:   return "eos";
    case STOP_TYPE_WORD:  return "word";
    case STOP_TYPE_LIMIT: return "limit";
    default:              return "none";
    }
}


inline std::string get_model_name(std::string path)
{
    std::string filename = path.substr(path.find_last_of("/\\") + 1);
    return filename;
};


static json format_final_response_oaicompat(const json& request, json result, const std::string& completion_id, bool streaming = false) {
    bool stopped_word = result.count("stopped_word") != 0;
    bool stopped_eos = json_value(result, "stopped_eos", false);
    int num_tokens_predicted = json_value(result, "tokens_predicted", 0);
    int num_prompt_tokens = json_value(result, "tokens_evaluated", 0);
    std::string content = json_value(result, "content", std::string(""));

    std::string finish_reason = "length";
    if (stopped_word || stopped_eos) {
        finish_reason = "stop";
    }

    json choices =
        streaming ? json::array({ json{{"finish_reason", finish_reason},
                                        {"index", 0},
                                        {"delta", json::object()}} })
        : json::array({ json{{"finish_reason", finish_reason},
                              {"index", 0},
                              {"message", json{{"content", content},
                                               {"role", "assistant"}}}} });

    std::time_t t = std::time(0);

    json res = json{
        {"choices", choices},
        {"created", t},
        {"model",
            json_value(request, "model", std::string(DEFAULT_OAICOMPAT_MODEL))},
        {"object", streaming ? "chat.completion.chunk" : "chat.completion"},
        {"usage", json {
            {"completion_tokens", num_tokens_predicted},
            {"prompt_tokens",     num_prompt_tokens},
            {"total_tokens",      num_tokens_predicted + num_prompt_tokens}
        }},
        {"id", completion_id}
    };

    if (server_verbose) {
        res["__verbose"] = result;
    }

    if (result.contains("completion_probabilities")) {
        res["completion_probabilities"] = json_value(result, "completion_probabilities", json::array());
    }

    return res;
}

// return value is vector as there is one case where we might need to generate two responses
static std::vector<json> format_partial_response_oaicompat(server_task_result task_result, const std::string& completion_id) {
    json result = task_result.data;
    std::cout << result.dump(4) << std::endl;
    if (!result.contains("model") || !result.contains("oaicompat_token_ctr")) {
        return std::vector<json>({ result });
    }

    bool first = json_value(result, "oaicompat_token_ctr", 0) == 0;
    std::string modelname = json_value(result, "model", std::string(DEFAULT_OAICOMPAT_MODEL));

    bool stopped_word = json_value(result, "stopped_word", false);
    bool stopped_eos = json_value(result, "stopped_eos", false);
    bool stopped_limit = json_value(result, "stopped_limit", false);
    std::string content = json_value(result, "content", std::string(""));

    std::string finish_reason;
    if (stopped_word || stopped_eos) {
        finish_reason = "stop";
    }
    if (stopped_limit) {
        finish_reason = "length";
    }

    std::time_t t = std::time(0);

    json choices;

    if (!finish_reason.empty()) {
        choices = json::array({ json{{"finish_reason", finish_reason},
                                    {"index", 0},
                                    {"delta", json::object()}} });
    }
    else {
        if (first) {
            if (content.empty()) {
                choices = json::array({ json{{"finish_reason", nullptr},
                                            {"index", 0},
                                            {"delta", json{{"role", "assistant"}}}} });
            }
            else {
                // We have to send this as two updates to conform to openai behavior
                json initial_ret = json{ {"choices", json::array({json{
                                        {"finish_reason", nullptr},
                                        {"index", 0},
                                        {"delta", json{
                                            {"role", "assistant"}
                                        }}}})},
                            {"created", t},
                            {"id", completion_id},
                            {"model", modelname},
                            {"object", "chat.completion.chunk"} };

                json second_ret = json{
                            {"choices", json::array({json{{"finish_reason", nullptr},
                                                            {"index", 0},
                                                            {"delta", json{
                                                            {"content", content}}}
                                                            }})},
                            {"created", t},
                            {"id", completion_id},
                            {"model", modelname},
                            {"object", "chat.completion.chunk"} };

                return std::vector<json>({ initial_ret, second_ret });
            }
        }
        else {
            // Some idiosyncrasy in task processing logic makes several trailing calls
            // with empty content, we ignore these at the calee site.
            if (content.empty()) {
                return std::vector<json>({ json::object() });
            }

            choices = json::array({ json{
                {"finish_reason", nullptr},
                {"index", 0},
                {"delta",
                json{
                    {"content", content},
                }},
            } });
        }
    }

    json ret = json{
        {"choices", choices},
        {"created", t},
        {"id",      completion_id},
        {"model",   modelname},
        {"object",  "chat.completion.chunk"}
    };

    if (task_result.timings.prompt_n != -1) {
        ret.push_back({ "timings", task_result.timings.to_json() });
    }

    //
    if (!finish_reason.empty()) {
        int num_tokens_predicted = json_value(result, "tokens_predicted", 0);
        int num_prompt_tokens = json_value(result, "tokens_evaluated", 0);
        ret.push_back({ "usage", json {
            {"completion_tokens", num_tokens_predicted},
            {"prompt_tokens",     num_prompt_tokens},
            {"total_tokens",      num_tokens_predicted + num_prompt_tokens}
        } });
    }

    return std::vector<json>({ ret });
}


static json format_embeddings_response_oaicompat(const json& request, const json& embeddings, bool use_base64 = false) {
    json data = json::array();
    int32_t n_tokens = 0;
    int i = 0;
    for (const auto& elem : embeddings) {
        json embedding_obj;

        if (use_base64) {
            const auto& vec = json_value(elem, "embedding", json::array()).get<std::vector<float>>();
            const char* data_ptr = reinterpret_cast<const char*>(vec.data());
            size_t data_size = vec.size() * sizeof(float);
            embedding_obj = {
                {"embedding", base64::encode(data_ptr, data_size)},
                {"index", i++},
                {"object", "embedding"},
                {"encoding_format", "base64"}
            };
        }
        else {
            embedding_obj = {
                {"embedding", json_value(elem, "embedding", json::array())},
                {"index", i++},
                {"object", "embedding"}
            };
        }
        data.push_back(embedding_obj);
        n_tokens += json_value(elem, "tokens_evaluated", 0);
    }
    json res = json{
        {"model", json_value(request, "model", std::string(DEFAULT_OAICOMPAT_MODEL))},
        {"object", "list"},
        {"usage", json {
            {"prompt_tokens", n_tokens},
            {"total_tokens", n_tokens}
        }},
        {"data", data}
    };

    return res;
}

static void log_server_request(const httplib::Request & req, const httplib::Response & res) {
    // skip GH copilot requests when using default port
    if (req.path == "/v1/health" || req.path == "/v1/completions") {
        return;
    }

    LOG_INFO("request", {
        {"remote_addr", req.remote_addr},
        {"remote_port", req.remote_port},
        {"status",      res.status},
        {"method",      req.method},
        {"path",        req.path},
        {"params",      req.params},
    });

    LOG_VERBOSE("request", {
        {"request",  req.body},
        {"response", res.body},
    });
}

// generator-like API for server responses, support pooling connection state and aggregating results
struct server_response_reader {
    std::unordered_set<int> id_tasks;
    server_context& ctx_server;
    size_t received_count = 0;
    bool cancelled = false;

    server_response_reader(server_context& ctx_server) : ctx_server(ctx_server) {}
    ~server_response_reader() {
        stop();
    }

    void post_tasks(std::vector<server_task>&& tasks) {       
        id_tasks = server_task::get_list_id(tasks);
        ctx_server.queue_results.add_waiting_tasks(tasks);
        ctx_server.queue_tasks.post(std::move(tasks));
    }
    
    bool has_next() {
        return !cancelled && received_count < id_tasks.size();
    }

    // cancel-cascade fix: true only if one of THIS reader's tasks is on a
    // slot (the active decode). Used to gate llama_decode_stop() so a queued/
    // deferred task's disconnect cannot abort another task's active decode via
    // the process-global stop_internal_decode flag. Best-effort cross-thread
    // read (slots are not resized at runtime; same race class as the global).
    bool any_task_on_slot() const {
        for (const auto & slot : ctx_server.slots) {
            if (slot.is_processing() && id_tasks.count(slot.id_task)) return true;
        }
        return false;
    }

    // return nullptr if should_stop() is true before receiving a result
    // note: if one error is received, it will stop further processing and return error result
    server_task_result_ptr next(const std::function<bool()>& should_stop) {
        while (true) {
            server_task_result_ptr result = ctx_server.queue_results.recv_with_timeout(id_tasks, HTTP_POLLING_SECONDS);
            if (result == nullptr) {
                // timeout, check stop condition
                if (should_stop()) {
                    LOG_INF("%s", "stopping wait for next result due to should_stop condition\n");
                    return nullptr;
                }
            }
            else {
                if (result->is_error()) {
                    stop(); // cancel remaining tasks
                    LOG_INF("%s", "received error result, stopping further processing\n");
                    return result;
                }
                if (result->is_stop()) {
                    received_count++;
                }
                return result;
            }
        }

        // should not reach here
    }

    struct batch_response {
        bool is_terminated = false; // if true, indicates that processing was stopped before all results were received
        std::vector<server_task_result_ptr> results;
        server_task_result_ptr error; // nullptr if no error
    };

    batch_response wait_for_all(const std::function<bool()>& should_stop) {
        batch_response batch_res;
        batch_res.results.resize(id_tasks.size());
        while (has_next()) {
            auto res = next(should_stop);
            if (res == nullptr) {
                batch_res.is_terminated = true;
                return batch_res;
            }
            if (res->error) {
                batch_res.error = std::move(res);
                return batch_res;
            }
            const size_t idx = res->get_index();
            GGML_ASSERT(idx < batch_res.results.size() && "index out of range");
            GGML_ASSERT(batch_res.results[idx] == nullptr && "duplicate result received");
            batch_res.results[idx] = std::move(res);
        }
        return batch_res;
    }

    void stop() {
        fprintf(stderr, "DEBUG: server_response_reader::stop() called\n");

        ctx_server.queue_results.remove_waiting_task_ids(id_tasks);
        if (has_next() && !cancelled) {
            // if tasks is not finished yet, cancel them
            cancelled = true;
            std::vector<server_task> cancel_tasks;
            cancel_tasks.reserve(id_tasks.size());
            for (const auto& id_task : id_tasks) {
                SRV_WRN("cancel task, id_task = %d\n", id_task);
                server_task task(SERVER_TASK_TYPE_CANCEL);
                task.id_target = id_task;
                ctx_server.queue_results.remove_waiting_task_id(id_task);
                cancel_tasks.push_back(std::move(task));
            }
            // push to beginning of the queue, so it has highest priority
            ctx_server.queue_tasks.post(std::move(cancel_tasks), true);
        }
        else {
            LOG_INF("%s", "all tasks already finished, no need to cancel\n");
        }
    }
};

auto res_err = [](httplib::Response& res, json error_data) {
    json final_response{ {"error", error_data} };
    res.set_content(safe_json_to_str(final_response), MIMETYPE_JSON);
    res.status = json_value(error_data, "code", 500);
};

auto res_ok = [](httplib::Response& res, const json& data) {
    res.set_content(data.dump(), "application/json; charset=utf-8");
    res.status = 200;
};

std::function<void(int)> shutdown_handler;
std::atomic_flag is_terminating = ATOMIC_FLAG_INIT;

inline void signal_handler(int signal) {
    if (is_terminating.test_and_set()) {
        // in case it hangs, we can force terminate the server by hitting Ctrl+C twice
        // this is for better developer experience, we can remove when the server is stable enough
        fprintf(stderr, "Received second interrupt, terminating immediately.\n");
        exit(1);
    }

    shutdown_handler(signal);
}

static void log_prompt(const gpt_params & params_base, const json & body) {
    if (params_base.minilog) {
        LOG_TEE("Prompt:\n%s\n", body.dump(4).c_str());
    }
}

int main(int argc, char ** argv) {
#if SERVER_VERBOSE != 1
    log_disable();
#endif
    // own arguments required by this example
    gpt_params params;

    if (!gpt_params_parse(argc, argv, params)) {
        gpt_params_print_usage(argc, argv, params);
        return 1;
    }

    // parse arguments from environment variables
    gpt_params_parse_from_env(params);

    // TODO: not great to use extern vars
    server_log_json = params.log_json;
    server_verbose = params.verbosity > 0;


    // struct that contains llama context and inference
    server_context ctx_server;

    if (!params.system_prompt.empty()) {
        ctx_server.system_prompt_set(params.system_prompt);
    }

    if (params.model_alias == "unknown") {
        params.model_alias = params.model;
    }

    llama_backend_init();
    llama_numa_init(params.numa);

    LOG_INFO("build info", {
        {"build",  LLAMA_BUILD_NUMBER},
        {"commit", LLAMA_COMMIT}
    });

    LOG_INFO("system info", {
        {"n_threads",       params.n_threads},
        {"n_threads_batch", params.n_threads_batch},
        {"total_threads",   std::thread::hardware_concurrency()},
        {"system_info",     llama_print_system_info()},
    });

    std::unique_ptr<httplib::Server> svr;
#ifdef CPPHTTPLIB_OPENSSL_SUPPORT
    if (params.ssl_file_key != "" && params.ssl_file_cert != "") {
        LOG_INFO("Running with SSL", {{"key", params.ssl_file_key}, {"cert", params.ssl_file_cert}});
        svr.reset(
            new httplib::SSLServer(params.ssl_file_cert.c_str(), params.ssl_file_key.c_str())
        );
    } else {
        LOG_INFO("Running without SSL", {});
        svr.reset(new httplib::Server());
    }
#else
    svr.reset(new httplib::Server());
#endif

    std::atomic<server_state> state{SERVER_STATE_LOADING_MODEL};

    svr->set_default_headers({{"Server", "ik_llama.cpp"}});

    // Enable TCP_NODELAY for immediate packet delivery — critical for low-latency
    // streaming of binary chunks from generation. Disables Nagle's algorithm so each
    // send() call becomes an immediate TCP packet without waiting for coalescing.
    svr->set_tcp_nodelay(true);

    svr->set_logger(log_server_request);



    svr->set_exception_handler([](const httplib::Request &, httplib::Response & res, std::exception_ptr ep) {
        std::string message;
        try {
            std::rethrow_exception(std::move(ep));
        } catch (std::exception & e) {
            message = e.what();
        } catch (...) {
            message = "Unknown Exception";
        }

        json formatted_error = format_error_response(message, ERROR_TYPE_SERVER);
        LOG_VERBOSE("Got exception", formatted_error);
        res_err(res, formatted_error);
    });

    svr->set_error_handler([](const httplib::Request &, httplib::Response & res) {
        if (res.status == 404) {
            res_err(res, format_error_response("File Not Found", ERROR_TYPE_NOT_FOUND));
        }
        // for other error codes, we skip processing here because it's already done by res_err()
    });

    // set timeouts and change hostname and port
    svr->set_read_timeout (params.timeout_read);
    svr->set_write_timeout(params.timeout_write);

    if (!svr->bind_to_port(params.hostname, params.port)) {
        fprintf(stderr, "\ncouldn't bind to server socket: hostname=%s port=%d\n\n", params.hostname.c_str(), params.port);
        return 1;
    }

    std::unordered_map<std::string, std::string> log_data;

    log_data["hostname"] = params.hostname;
    log_data["port"]     = std::to_string(params.port);

    if (params.api_keys.size() == 1) {
        auto key = params.api_keys[0];
        log_data["api_key"] = "api_key: ****" + key.substr(std::max((int)(key.length() - 4), 0));
    } else if (params.api_keys.size() > 1) {
        log_data["api_key"] = "api_key: " + std::to_string(params.api_keys.size()) + " keys loaded";
    }

    // Necessary similarity of prompt for slot selection
    ctx_server.slot_prompt_similarity = params.slot_prompt_similarity;
    ctx_server.cache_ram_n_min = params.cache_ram_n_min;
    ctx_server.cache_ram_similarity = params.cache_ram_similarity;
#ifdef SQLITE3_MODERN_CPP_SUPPORT
    auto db_handle = std::make_shared<DatabaseHandle>(params.sql_save_file);
    bool sqlite_extension_loaded = false;
    if (!params.sqlite_zstd_ext_file.empty()) {
        auto* conn = db_handle->db.connection().get();
        sqlite3_enable_load_extension(conn, 1);
        char* errmsg = nullptr;
        const int rc = sqlite3_load_extension(
            conn,
            params.sqlite_zstd_ext_file.c_str(),
            nullptr,
            &errmsg
        );
        if(rc != SQLITE_OK) {
            const std::string err = errmsg ? errmsg : "Unknown extension error";
            sqlite3_free(errmsg);
            LOG_WARNING("Failed to load extension", {{"err", err}});
        }
	else {
            sqlite_extension_loaded = true;
        }
        sqlite3_enable_load_extension(conn, 0);
    }
#else
    auto db_handle = false;
#endif
    // load the model
    if (!ctx_server.load_model(params)) {
        state.store(SERVER_STATE_ERROR);
        return 1;
    } else {
        try {
            ctx_server.init();
        } catch (const std::exception & e) {
            LOG_ERROR("server init failed", {{"error", e.what()}});
            state.store(SERVER_STATE_ERROR);
            return 1;
        }
        state.store(SERVER_STATE_READY);
    }

    LOG_INFO("model loaded", {});

    const auto model_meta = ctx_server.model_meta();

    // print sample chat example to make it clear which template is used

    //    LOG_INFO("chat template", {
    //    {"chat_template", common_chat_templates_source(ctx_server.chat_templates.get())},
    //});

    //LOG_INFO("chat template", {
    //    {"chat_example", common_chat_format_example(ctx_server.chat_templates.get(), ctx_server.params_base.use_jinja, {}).c_str()
    //    },
    //        {"built_in",     params.chat_template.empty()},
    //    });
    //
    // Middlewares
    //

    auto middleware_validate_api_key = [&params](const httplib::Request & req, httplib::Response & res) {
        static const std::unordered_set<std::string> public_endpoints = {
            "/health",
            "/v1/health",
            "/models",
            "/v1/models",
            "/api/tags"
        };

        // If API key is not set, skip validation
        if (params.api_keys.empty()) {
            return true;
        }

        // If path is public or is static file, skip validation
        if (public_endpoints.find(req.path) != public_endpoints.end() || req.path == "/") {
            return true;
        }

        // Check for API key in the header
        auto auth_header = req.get_header_value("Authorization");

        std::string prefix = "Bearer ";
        if (auth_header.substr(0, prefix.size()) == prefix) {
            std::string received_api_key = auth_header.substr(prefix.size());
            if (std::find(params.api_keys.begin(), params.api_keys.end(), received_api_key) != params.api_keys.end()) {
                return true; // API key is valid
            }
        }

        auth_header = req.get_header_value("X-Api-Key");

        if (std::find(params.api_keys.begin(), params.api_keys.end(), auth_header) != params.api_keys.end()) {
            return true; // API key is valid
        }

        // API key is invalid or not provided
        res.status = 401;
        res.set_content(
            (json {
                {"error", {
                    {"message", "Invalid API Key"},
                    {"type", "authentication_error"},
                    {"code", 401}
                }}
            }).dump(-1, ' ', false, json::error_handler_t::replace),
            "application/json; charset=utf-8"
        );
        LOG_WARNING("Unauthorized: Invalid API Key\n", {});
        return false;
    };

    auto middleware_server_state = [&state](const httplib::Request& req, httplib::Response& res) {
        server_state current_state = state.load();
        if (current_state == SERVER_STATE_LOADING_MODEL) {
            auto tmp = string_split<std::string>(req.path, '.');
            if (req.path == "/" || tmp.back() == "html") {
                res.set_content(reinterpret_cast<const char*>(loading_html), loading_html_len, "text/html; charset=utf-8");
                res.status = 503;
            }
            else if (req.path == "/models" || req.path == "/v1/models" || req.path == "/api/tags") {
                // allow the models endpoint to be accessed during loading
                return true;
            }
            else {
                res_err(res, format_error_response("Loading model", ERROR_TYPE_UNAVAILABLE));
            }
            return false;
        }
        return true;
    };

    // register server middlewares
    svr->set_pre_routing_handler([&middleware_validate_api_key, &middleware_server_state](const httplib::Request& req, httplib::Response& res) {
        res.set_header("Access-Control-Allow-Origin", req.get_header_value("Origin"));
        // If this is OPTIONS request, skip validation because browsers don't include Authorization header
        if (req.method == "OPTIONS") {
            res.set_header("Access-Control-Allow-Credentials", "true");
            res.set_header("Access-Control-Allow-Methods", "GET, POST");
            res.set_header("Access-Control-Allow-Headers", "*");
            res.set_content("", "text/html"); // blank response, no data
            return httplib::Server::HandlerResponse::Handled; // skip further processing
        }
        if (!middleware_server_state(req, res)) {
            return httplib::Server::HandlerResponse::Handled;
        }
        if (!middleware_validate_api_key(req, res)) {
            return httplib::Server::HandlerResponse::Handled;
        }
        return httplib::Server::HandlerResponse::Unhandled;
        });

    //
    // Route handlers (or controllers)
    //

    const auto handle_health = [&](const httplib::Request & req, httplib::Response & res) {
        server_state current_state = state.load();
        switch (current_state) {
            case SERVER_STATE_READY:
                {
                    // request slots data using task queue
                    server_task task;
                    task.id   = ctx_server.queue_tasks.get_new_id();
                    task.type = SERVER_TASK_TYPE_METRICS;
                    task.id_target = -1;

                    ctx_server.queue_results.add_waiting_task_id(task.id);
                    ctx_server.queue_tasks.post(std::move(task));

                    // get the result
                    server_task_result result = ctx_server.queue_results.recv(task.id);
                    ctx_server.queue_results.remove_waiting_task_id(task.id);

                    const int n_idle_slots       = result.data.at("idle");
                    const int n_processing_slots = result.data.at("processing");

                    json health = {
                        {"status",           "ok"},
                        {"slots_idle",       n_idle_slots},
                        {"slots_processing", n_processing_slots}
                    };

                    res.status = 200; // HTTP OK
                    if (params.endpoint_slots && req.has_param("include_slots")) {
                        health["slots"] = result.data.at("slots");
                    }

                    if (n_idle_slots == 0) {
                        health["status"] = "no slot available";
                        if (req.has_param("fail_on_no_slot")) {
                            res.status = 503; // HTTP Service Unavailable
                        }
                    }

                    res.set_content(health.dump(), "application/json");

                    const char * hotswap_env = std::getenv("LLAMA_HOTSWAP_ENABLED");
                    if (hotswap_env) {
                        // WARNING: llama_reload_changed_tensors is NOT thread-safe with active inference.
                        // Best effort: only attempt the reload when no slot is processing (a request
                        // arriving between the metrics snapshot and the reload can still race it).
                        if (n_processing_slots > 0) {
                            LOG_INFO("hotswap: skipping tensor reload, slots are processing", {{"processing", n_processing_slots}});
                        } else if (llama_reload_changed_tensors(ctx_server.ctx)) {
                            // KV cache entries and cached prompts were computed with the
                            // previous weights; drop them so they cannot be reused.
                            ctx_server.kv_cache_clear();
                            for (auto & slot : ctx_server.slots) {
                                slot.cache_tokens.clear();
                            }
                            LOG_INFO("hotswap: tensors reloaded; KV cache and cached prompts cleared", {});
                        }
                    }

                    break;
                }
            case SERVER_STATE_LOADING_MODEL:
                {
                    res_err(res, format_error_response("Loading model", ERROR_TYPE_UNAVAILABLE));
                } break;
            case SERVER_STATE_ERROR:
                {
                    res_err(res, format_error_response("Model failed to load", ERROR_TYPE_SERVER));
                } break;
        }
    };

    const auto handle_slots = [&](const httplib::Request &, httplib::Response & res) {
        if (!params.endpoint_slots) {
            res_err(res, format_error_response("This server does not support slots endpoint.", ERROR_TYPE_NOT_SUPPORTED));
            return;
        }

        // request slots data using task queue
        server_task task;
        task.id = ctx_server.queue_tasks.get_new_id();
        task.id_multi  = -1;
        task.id_target = -1;
        task.type = SERVER_TASK_TYPE_METRICS;

        ctx_server.queue_results.add_waiting_task_id(task.id);
        ctx_server.queue_tasks.post(std::move(task));

        // get the result
        server_task_result result = ctx_server.queue_results.recv(task.id);
        ctx_server.queue_results.remove_waiting_task_id(task.id);

        res.set_content(result.data.at("slots").dump(), "application/json");
        res.status = 200; // HTTP OK
    };

    const auto handle_metrics = [&](const httplib::Request &, httplib::Response & res) {
        if (!params.endpoint_metrics) {
            res_err(res, format_error_response("This server does not support metrics endpoint.", ERROR_TYPE_NOT_SUPPORTED));
            return;
        }

        // request slots data using task queue
        server_task task;
        task.id = ctx_server.queue_tasks.get_new_id();
        task.id_multi  = -1;
        task.id_target = -1;
        task.type = SERVER_TASK_TYPE_METRICS;
        task.data.push_back({{"reset_bucket", true}});

        ctx_server.queue_results.add_waiting_task_id(task.id);
        ctx_server.queue_tasks.post(std::move(task));

        // get the result
        server_task_result result = ctx_server.queue_results.recv(task.id);
        ctx_server.queue_results.remove_waiting_task_id(task.id);

        json data = result.data;

        const uint64_t n_prompt_tokens_processed = data.at("n_prompt_tokens_processed");
        const uint64_t t_prompt_processing       = data.at("t_prompt_processing");

        const uint64_t n_tokens_predicted  = data.at("n_tokens_predicted");
        const uint64_t t_tokens_generation = data.at("t_tokens_generation");

        const int32_t kv_cache_used_cells = data.at("kv_cache_used_cells");

        // metrics definition: https://prometheus.io/docs/practices/naming/#metric-names
        json all_metrics_def = json {
            {"counter", {{
                    {"name",  "prompt_tokens_total"},
                    {"help",  "Number of prompt tokens processed."},
                    {"value",  (uint64_t) data.at("n_prompt_tokens_processed_total")}
            }, {
                    {"name",  "prompt_seconds_total"},
                    {"help",  "Prompt process time"},
                    {"value",  (uint64_t) data.at("t_prompt_processing_total") / 1.e3}
            }, {
                    {"name",  "tokens_predicted_total"},
                    {"help",  "Number of generation tokens processed."},
                    {"value",  (uint64_t) data.at("n_tokens_predicted_total")}
            }, {
                    {"name",  "tokens_predicted_seconds_total"},
                    {"help",  "Predict process time"},
                    {"value",  (uint64_t) data.at("t_tokens_generation_total") / 1.e3}
            }}},
            {"gauge", {{
                    {"name",  "prompt_tokens_seconds"},
                    {"help",  "Average prompt throughput in tokens/s."},
                    {"value",  n_prompt_tokens_processed ? 1.e3 / t_prompt_processing * n_prompt_tokens_processed : 0.}
            },{
                    {"name",  "predicted_tokens_seconds"},
                    {"help",  "Average generation throughput in tokens/s."},
                    {"value",  n_tokens_predicted ? 1.e3 / t_tokens_generation * n_tokens_predicted : 0.}
            },{
                    {"name",  "kv_cache_usage_ratio"},
                    {"help",  "KV-cache usage. 1 means 100 percent usage."},
                    {"value",  1. * kv_cache_used_cells / params.n_ctx}
            },{
                    {"name",  "kv_cache_tokens"},
                    {"help",  "KV-cache tokens."},
                    {"value",  (uint64_t) data.at("kv_cache_tokens_count")}
            },{
                    {"name",  "requests_processing"},
                    {"help",  "Number of request processing."},
                    {"value",  (uint64_t) data.at("processing")}
            },{
                    {"name",  "requests_deferred"},
                    {"help",  "Number of request deferred."},
                    {"value",  (uint64_t) data.at("deferred")}
            }}}
        };

        std::stringstream prometheus;

        for (const auto & el : all_metrics_def.items()) {
            const auto & type        = el.key();
            const auto & metrics_def = el.value();

            for (const auto & metric_def : metrics_def) {
                const std::string name = metric_def.at("name");
                const std::string help = metric_def.at("help");

                auto value = json_value(metric_def, "value", 0.);
                prometheus << "# HELP llamacpp:" << name << " " << help  << "\n"
                            << "# TYPE llamacpp:" << name << " " << type  << "\n"
                            << "llamacpp:"        << name << " " << value << "\n";
            }
        }

        const int64_t t_start = data.at("t_start");
        res.set_header("Process-Start-Time-Unix", std::to_string(t_start));

        res.set_content(prometheus.str(), "text/plain; version=0.0.4");
        res.status = 200; // HTTP OK
    };

    const auto handle_slots_save = [&ctx_server, &params](const httplib::Request & req, httplib::Response & res, int id_slot) {
        json request_data = json::parse(req.body);
        std::string filename = request_data.at("filename");
        if (!fs_validate_filename(filename)) {
            res_err(res, format_error_response("Invalid filename", ERROR_TYPE_INVALID_REQUEST));
            return;
        }
        std::string filepath = params.slot_save_path + filename;

        server_task task;
        task.type = SERVER_TASK_TYPE_SLOT_SAVE;
        task.data = {
            { "id_slot", id_slot },
            { "filename", filename },
            { "filepath", filepath }
        };

        const int id_task = ctx_server.queue_tasks.post(std::move(task));
        ctx_server.queue_results.add_waiting_task_id(id_task);

        server_task_result result = ctx_server.queue_results.recv(id_task);
        ctx_server.queue_results.remove_waiting_task_id(id_task);

        if (result.error) {
            res_err(res, result.data);
        } else {
            res.set_content(result.data.dump(), "application/json");
        }
    };

    const auto handle_slots_restore = [&ctx_server, &params](const httplib::Request & req, httplib::Response & res, int id_slot) {
        json request_data = json::parse(req.body);
        std::string filename = request_data.at("filename");
        if (!fs_validate_filename(filename)) {
            res_err(res, format_error_response("Invalid filename", ERROR_TYPE_INVALID_REQUEST));
            return;
        }
        std::string filepath = params.slot_save_path + filename;

        server_task task;
        task.type = SERVER_TASK_TYPE_SLOT_RESTORE;
        task.data = {
            { "id_slot", id_slot },
            { "filename", filename },
            { "filepath", filepath }
        };

        const int id_task = ctx_server.queue_tasks.post(std::move(task));
        ctx_server.queue_results.add_waiting_task_id(id_task);

        server_task_result result = ctx_server.queue_results.recv(id_task);
        ctx_server.queue_results.remove_waiting_task_id(id_task);

        if (result.error) {
            res_err(res, result.data);
        } else {
            res.set_content(result.data.dump(), "application/json");
        }
    };

    const auto handle_slots_erase = [&ctx_server](const httplib::Request & /* req */, httplib::Response & res, int id_slot) {
        server_task task;
        task.type = SERVER_TASK_TYPE_SLOT_ERASE;
        task.data = {
            { "id_slot", id_slot },
        };

        const int id_task = ctx_server.queue_tasks.post(std::move(task));
        ctx_server.queue_results.add_waiting_task_id(id_task);

        server_task_result result = ctx_server.queue_results.recv(id_task);
        ctx_server.queue_results.remove_waiting_task_id(id_task);

        if (result.error) {
            res_err(res, result.data);
        } else {
            res.set_content(result.data.dump(), "application/json");
        }
    };

    const auto handle_slots_action = [&handle_slots_save, &handle_slots_restore, &handle_slots_erase](const httplib::Request & req, httplib::Response & res) {
        std::string id_slot_str = req.path_params.at("id_slot");
        int id_slot;

        try {
            id_slot = std::stoi(id_slot_str);
        } catch (const std::exception &) {
            res_err(res, format_error_response("Invalid slot ID", ERROR_TYPE_INVALID_REQUEST));
            return;
        }

        std::string action = req.get_param_value("action");

        if (action == "save") {
            handle_slots_save(req, res, id_slot);
        } else if (action == "restore") {
            handle_slots_restore(req, res, id_slot);
        } else if (action == "erase") {
            handle_slots_erase(req, res, id_slot);
        } else {
            res_err(res, format_error_response("Invalid action", ERROR_TYPE_INVALID_REQUEST));
        }
    };

    const auto handle_props = [&ctx_server](const httplib::Request & req, httplib::Response & res) {
        std::string template_key = "tokenizer.chat_template", curr_tmpl;
        int32_t tlen = llama_model_meta_val_str(ctx_server.model, template_key.c_str(), nullptr, 0);
        if (tlen > 0) {
            std::vector<char> curr_tmpl_buf(tlen + 1, 0);
            if (llama_model_meta_val_str(ctx_server.model, template_key.c_str(), curr_tmpl_buf.data(), curr_tmpl_buf.size()) == tlen) {
                curr_tmpl = std::string(curr_tmpl_buf.data(), tlen);
            }
        }
        std::string tmpl_default = common_chat_templates_source(ctx_server.chat_params.tmpls.get(), "");
        std::string tmpl_tools = common_chat_templates_source(ctx_server.chat_params.tmpls.get(), "tool_use");

        json data = {
            { "system_prompt",               ctx_server.system_prompt.c_str() },
            { "model_alias",                 ctx_server.params_base.model_alias },
            { "model_path",                  ctx_server.params_base.model},
            { "default_generation_settings", ctx_server.default_generation_settings_for_props },
            { "total_slots",                 ctx_server.params_base.n_parallel },
            { "model_name",                  get_model_name(ctx_server.params_base.model)},
            { "chat_template",               tmpl_default },
            { "chat_template_caps",      ctx_server.chat_template_caps },
            { "bos_token",                   common_token_to_piece(ctx_server.ctx, llama_token_bos(ctx_server.model), /* special= */ true)},
            { "eos_token",                   common_token_to_piece(ctx_server.ctx, llama_token_eos(ctx_server.model), /* special= */ true)},
            { "model_path",                  ctx_server.params_base.model },
            { "modalities",                  json {
                {"vision", ctx_server.chat_params.allow_image},
                {"audio",  ctx_server.chat_params.allow_audio},
            } },
            { "n_ctx",                       ctx_server.n_ctx },
            { "cors_proxy_enabled",          ctx_server.params_base.webui_mcp_proxy},

        };

        if (ctx_server.params_base.use_jinja) {
            if (!tmpl_tools.empty()) {
                data["chat_template_tool_use"] = tmpl_tools;
            }
        }
        res.set_content(data.dump(), "application/json; charset=utf-8");
    };

    const auto handle_props_simple = [&ctx_server](const httplib::Request& req, httplib::Response& res) {
        res.set_header("Access-Control-Allow-Origin", req.get_header_value("Origin"));
        int n_past = 0;
        int slot_id = 0;
        for (server_slot& slot : ctx_server.slots) {
            if (slot.n_past > n_past) {
                n_past = slot.n_past;
                slot_id = slot.id;
            }
        }
        json data = {
            { "model_name",                  get_model_name(ctx_server.params_base.model)},
            { "model_path",                  ctx_server.params_base.model },
            { "modalities",                  json {
                {"vision", ctx_server.chat_params.allow_image},
                {"audio",  ctx_server.chat_params.allow_audio},
            } },
             { "n_ctx",                       ctx_server.n_ctx }
        };
        res.set_content(data.dump(), "application/json; charset=utf-8");
    };


    // handle completion-like requests (completion, chat, infill)
    // we can optionally provide a custom format for partial results and final results
    const auto handle_completions_impl = [&ctx_server, &params](
        server_task_type type,
        json& data,
        const std::vector<raw_buffer>& files,
        const std::function<bool()>& is_connection_closed,
        httplib::Response& res,
        oaicompat_type oaicompat) -> void {
            GGML_ASSERT(type == SERVER_TASK_TYPE_COMPLETION || type == SERVER_TASK_TYPE_INFILL);

            const auto completion_id = gen_chatcmplid();
            // need to store the reader as a pointer, so that it won't be destroyed when the handle returns
            // use shared_ptr as it's shared between the chunked_content_provider() and on_complete()
            const auto rd = std::make_shared<server_response_reader>(ctx_server);

            try {
                std::vector<server_task> tasks;

                const auto& prompt = data.at("prompt");

                // process prompt
                std::vector<server_tokens> inputs;

                if (oaicompat && ctx_server.mctx != nullptr) {
                    // This is the case used by OAI compatible chat path with MTMD. TODO It can be moved to the path below.
                    inputs.push_back(process_mtmd_prompt(ctx_server.mctx, prompt.get<std::string>(), files));
                }
                else {
                    // Everything else, including multimodal completions.
                    inputs = tokenize_input_prompts(llama_get_vocab(ctx_server.ctx), ctx_server.mctx, prompt, true, true);
                }
                tasks.reserve(inputs.size());
                const std::string requested_model_name = json_value(data, "model", std::string());
                const std::string fallback_model_name = get_model_name(ctx_server.params_base.model);
                const std::string oaicompat_model_name = requested_model_name.empty()
                    ? fallback_model_name
                    : requested_model_name;
                for (size_t i = 0; i < inputs.size(); i++) {
                    server_task task = server_task(type);

                    task.id = ctx_server.queue_tasks.get_new_id();
                    task.index = i;

                    task.tokens = std::move(inputs[i]);
                    task.data = data;
                    //task.params = server_task::params_from_json_cmpl(
                    //    ctx_server.ctx,
                    //    ctx_server.params,
                    //    data);
                    task.id_slot = json_value(data, "id_slot", -1);

                    // OAI-compat
                    task.params.oaicompat = oaicompat;
                    task.params.oaicompat_cmpl_id = completion_id;
                    task.params.oaicompat_model = oaicompat_model_name;
                    tasks.push_back(std::move(task));
                }

                rd->post_tasks(std::move(tasks));
            }
            catch (const std::exception& e) {
                res_err(res, format_error_response(e.what(), ERROR_TYPE_INVALID_REQUEST));
                return;
            }
            bool stream = json_value(data, "stream", false);
            if (!stream) {
                // non-stream, wait for the results
                auto all_results = rd->wait_for_all(is_connection_closed);
                if (all_results.is_terminated) {
                    if (rd->any_task_on_slot()) llama_decode_stop(); // cancel-cascade fix: stop only if OUR task is the active decode
                    return; // connection is closed
                }
                else if (all_results.error) {
                    res_err(res, all_results.error->to_json());
                    return;
                }
                else {
                    json arr = json::array();
                    for (auto& res : all_results.results) {
                        GGML_ASSERT(dynamic_cast<server_task_result_cmpl_final*>(res.get()) != nullptr);
                        arr.push_back(res->to_json());
                    }
                    // if single request, return single object instead of array
                    res_ok(res, arr.size() == 1 ? arr[0] : arr);
                }
            }
            else {
                // in streaming mode, the first error must be treated as non-stream response
                // this is to match the OAI API behavior
                // ref: https://github.com/ggml-org/llama.cpp/pull/16486#discussion_r2419657309
                server_task_result_ptr first_result = rd->next(is_connection_closed);
                if (first_result == nullptr) {
                    if (rd->any_task_on_slot()) llama_decode_stop(); // cancel-cascade fix: stop only if OUR task is the active decode
                    return; // connection is closed
                }
                else if (first_result->is_error()) {
                    res_err(res, first_result->to_json());
                    return;
                }
                else {
                    GGML_ASSERT(
                        dynamic_cast<server_task_result_cmpl_partial*>(first_result.get()) != nullptr
                        || dynamic_cast<server_task_result_cmpl_final*>(first_result.get()) != nullptr
                    );
                }
                // next responses are streamed
                json first_result_json = first_result->to_json();
                const auto chunked_content_provider = [first_result_json, rd, oaicompat](size_t, httplib::DataSink& sink) mutable -> bool {
                    const auto sse = [oaicompat, &sink](const json& res) {
                        if (oaicompat == OAICOMPAT_TYPE_ANTHROPIC) {
                            return server_sent_anthropic_event(sink, res);
                        }
                        else if (oaicompat == OAICOMPAT_TYPE_RESP) {
                            return server_sent_oai_resp_event(sink, res);
                        }
                        else {
                            return server_sent_event(sink, res);
                        }
                    };
                    // flush the first result as it's not an error
                    if (!first_result_json.empty()) {
                        if (!sse(first_result_json)) {
                            sink.done();
                            return false; // sending failed, go to on_complete()
                        }
                        first_result_json.clear(); // mark as sent
                    }

                    // receive subsequent results
                    auto result = rd->next([&sink] { return !sink.is_writable(); });
                    if (result == nullptr) {
                        sink.done();
                        return false; // connection is closed, go to on_complete()
                    }

                    // send the results
                    json res_json = result->to_json();
                    bool ok = false;
                    if (result->is_error()) {
                        ok = server_sent_event(sink, json{ { "error", result->to_json() } });
                        sink.done();
                        return false; // go to on_complete()
                    }
                    else {
                        GGML_ASSERT(
                            dynamic_cast<server_task_result_cmpl_partial*>(result.get()) != nullptr
                            || dynamic_cast<server_task_result_cmpl_final*>(result.get()) != nullptr
                        );
                        ok = sse(res_json);
                    }

                    if (!ok) {
                        sink.done();
                        return false; // sending failed, go to on_complete()
                    }

                    // check if there is more data
                    if (!rd->has_next()) {
                        if (oaicompat != OAICOMPAT_TYPE_ANTHROPIC && oaicompat != OAICOMPAT_TYPE_NONE && oaicompat != OAICOMPAT_TYPE_RESP) {
                            static const std::string ev_done = "data: [DONE]\n\n";
                            sink.write(ev_done.data(), ev_done.size());
                        }
                        sink.done();
                        return false; // no more data, go to on_complete()
                    }

                    // has next data, continue
                    return true;
                };

                auto on_complete = [rd](bool) {
                    rd->stop();
                };
                res.set_chunked_content_provider("text/event-stream", chunked_content_provider, on_complete);
            }
    };

    const auto handle_completions = [&ctx_server, &handle_completions_impl](const httplib::Request & req, httplib::Response & res) {
        log_prompt(ctx_server.params_base, json::parse(req.body));
        auto data = json::parse(req.body);
        std::vector<raw_buffer> files; // dummy
        handle_completions_impl(
            SERVER_TASK_TYPE_COMPLETION,
            data,
            files,
            req.is_connection_closed,
            res,
            OAICOMPAT_TYPE_NONE);
    };

    // Binary token input handler - v0.2 self-describing wire format.
    // Wire format: [config_chunks...][request_chunk] where each chunk is [type:u8][flags:u8]
    // Config chunks are CFG_MAX_TOKENS..CFG_PRESENCE_PENALTY (0x10-0x86), followed by request type 0x01/0x02.
    // Request flags byte: bits[1:0]=count_enc, bits[3:2]=token_enc, bits[5:4]=prob_enc (off/u8/u16/u24).
    // Reserved bits [7:6] MUST be zero — non-zero terminates session with ERR_SESSION_TERMINATED.
    const auto handle_raw_tokens = [&ctx_server, &params](const httplib::Request & req, httplib::Response & res) {
        // Validate Content-Type for binary input — only v0.2 protocol supported.
        std::string ct = req.get_header_value("Content-Type");
        if (ct.find("application/octet-stream") == std::string::npos &&
            ct.find("application/vnd.ik-llama.tokens.v2+binary") == std::string::npos) {
            res_err(res, format_error_response(
                "Binary token endpoint requires Content-Type: application/octet-stream or application/vnd.ik-llama.tokens.v2+binary",
                ERROR_TYPE_INVALID_REQUEST));
            return;
        }

        // v0.2 minimum: at least 2 bytes (type + flags for the request chunk).
        if (req.body.size() < 2) {
            res_err(res, format_error_response("Request body too small for binary tokens", ERROR_TYPE_INVALID_REQUEST));
            return;
        }

        const uint8_t* data = reinterpret_cast<const uint8_t*>(req.body.data());
        size_t pos = 0;

        // --- Parse config override chunks (types 0x10-0x86) before the request chunk. ---
        std::map<uint8_t, uint32_t> uint_configs;
        std::map<uint8_t, float>     float_configs;
        bool saw_request = false;

        while (pos + 1 < req.body.size()) {
            uint8_t chunk_type = data[pos];
            if (chunk_type == BINARY_CHUNK_REQUEST || chunk_type == BINARY_CHUNK_THINKING_REQUEST) {
                saw_request = true;
                break;  // End of config chunks — request starts at `pos`.
            }

            // Check for error / finished / noop — these terminate parsing.
            if (chunk_type == BINARY_CHUNK_ERROR || chunk_type == BINARY_CHUNK_FINISHED ||
                chunk_type == BINARY_CHUNK_NOOP_PING) {
                break;
            }

            // Config chunks: uint32 configs are 0x10-0x15 (including CFG_N_PROBS), float configs are 0x80-0x86.
            bool is_float_cfg = (chunk_type >= CFG_TEMPERATURE && chunk_type <= CFG_PRESENCE_PENALTY);
            if (!is_float_cfg && !(chunk_type >= CFG_MAX_TOKENS && chunk_type <= CFG_N_PROBS)) {
                // Unknown chunk type before request — treat as end of config section.
                break;
            }

            if (pos + 2 > req.body.size()) break;  // Need at least type+flags.
            uint8_t cfg_flags = data[pos + 1];

            // Validate reserved bits in config chunk flags.
            if (cfg_flags & BINARY_RESERVED_BITS) {
                std::string err_msg = "Reserved flag bits set in config chunk 0x" + format_hex(chunk_type);
                res_err(res, format_error_response(err_msg, ERROR_TYPE_INVALID_REQUEST));
                return;
            }

            pos += 2;  // consume type + flags.

            if (is_float_cfg) {
                if (pos + 4 > req.body.size()) break;
                uint32_t fbits = (uint32_t)data[pos] | ((uint32_t)data[pos+1] << 8) |
                                 ((uint32_t)data[pos+2] << 16) | ((uint32_t)data[pos+3] << 24);
                float val;
                memcpy(&val, &fbits, sizeof(val));
                float_configs[chunk_type] = val;
            } else {
                if (pos + 4 > req.body.size()) break;
                uint32_t uval = (uint32_t)data[pos] | ((uint32_t)data[pos+1] << 8) |
                                ((uint32_t)data[pos+2] << 16) | ((uint32_t)data[pos+3] << 24);
                uint_configs[chunk_type] = uval;
            }
            pos += 4;  // consume value bytes.
        }

        if (!saw_request || pos + 2 > req.body.size()) {
            res_err(res, format_error_response("No request chunk found in binary token payload", ERROR_TYPE_INVALID_REQUEST));
            return;
        }

        uint8_t req_type = data[pos];
        uint8_t flags    = data[pos + 1];
        pos += 2;

        // --- Validate reserved bits (bits[7:6]) — non-zero terminates session. ---
        if (flags & BINARY_RESERVED_BITS) {
            LOG_ERR("Reserved flag bits set in request: 0x%02X", flags);
            std::string err_msg = "Reserved flag bits set: 0x" + format_hex(flags) +
                                  " — session terminated.";
            res_err(res, format_error_response(err_msg, ERROR_TYPE_INVALID_REQUEST));
            return;
        }

        // --- Auto-detect count encoding width. ---
        uint8_t count_enc = (uint8_t)(flags & BINARY_COUNT_ENCODING_MASK);
        int count_bytes = encoding_width_to_bytes(count_enc);
        if (count_bytes <= 0 || pos + count_bytes > req.body.size()) {
            res_err(res, format_error_response("Invalid count encoding in request flags", ERROR_TYPE_INVALID_REQUEST));
            return;
        }
        uint64_t token_count = read_variable_uint_le(data + pos, count_bytes);
        pos += count_bytes;

        if (token_count == 0) {
            res_err(res, format_error_response("Token count must be > 0", ERROR_TYPE_INVALID_REQUEST));
            return;
        }
        LOG_INF("v0.2 binary request: type=%d flags=0x%02X count=%llu count_enc=%d token_enc=%d prob_enc=%d",
                req_type, (unsigned)flags, (unsigned long long)token_count,
                (int)(count_enc & 0x03), (int)((flags >> 2) & 0x03), (int)((flags >> 4) & 0x03));

        // --- Auto-detect token encoding width. ---
        uint8_t token_enc = (uint8_t)((flags >> 2) & 0x03);
        int token_bytes = encoding_width_to_bytes(token_enc);
        if (token_bytes <= 0 || pos + (size_t)token_count * token_bytes > req.body.size()) {
            res_err(res, format_error_response("Truncated token data in v0.2 request", ERROR_TYPE_INVALID_REQUEST));
            return;
        }

        // --- Read tokens using auto-detected width. ---
        llama_tokens raw_tokens((int)token_count);
        uint32_t max_tok = 0;
        for (uint64_t i = 0; i < token_count; ++i) {
            uint32_t tid = static_cast<uint32_t>(read_variable_uint_le(data + pos, token_bytes));
            pos += token_bytes;

            if (tid > max_tok) max_tok = tid;

            // Validate token ID is within vocabulary range.
            if (tid >= llama_n_vocab(llama_get_model(ctx_server.ctx))) {
                res_err(res, format_error_response(
                    "Token ID exceeds model vocabulary size: " + std::to_string(tid),
                    ERROR_TYPE_INVALID_REQUEST));
                return;
            }
            raw_tokens[i] = static_cast<llama_token>(tid);
        }

        // --- Apply config overrides if any were sent. ---
        bool has_configs = !uint_configs.empty() || !float_configs.empty();
        std::string apply_err;
        if (has_configs) {
            struct slot_params sp{};
            sp.n_predict = params.n_predict;  // start from server default.
            common_params_sampling sparams{};
            sparams.top_k = params.sparams.top_k;
            sparams.temp = params.sparams.temp;
            sparams.top_p = params.sparams.top_p;
            sparams.tfs_z = params.sparams.tfs_z;
            sparams.typical_p = params.sparams.typical_p;
            sparams.penalty_repeat = params.sparams.penalty_repeat;
            sparams.penalty_freq = params.sparams.penalty_freq;
            sparams.penalty_present = params.sparams.penalty_present;

            if (!apply_config_overrides(uint_configs, float_configs, sparams, sp, apply_err)) {
                res_err(res, format_error_response("Config override error: " + apply_err, ERROR_TYPE_INVALID_REQUEST));
                return;
            }
            // Use overridden values for generation.
            params.n_predict = sp.n_predict;
            params.sparams.temp      = sparams.temp;
            params.sparams.top_p     = sparams.top_p;
            params.sparams.tfs_z     = sparams.tfs_z;
            params.sparams.typical_p = sparams.typical_p;
            params.sparams.penalty_repeat  = sparams.penalty_repeat;
            params.sparams.penalty_freq    = sparams.penalty_freq;
            params.sparams.penalty_present = sparams.penalty_present;
        }

        // --- Detect probability resolution from flags bits[5:4]. ---
        uint8_t prob_enc = (flags >> 4) & 0x03;
        bool has_probs = (prob_enc != 0);
        int prob_bytes = prob_to_pair_bytes(prob_enc);

        LOG_INF("v0.2 binary request complete: %llu tokens, config_overrides=%d, probs=%s (%d bytes/pair)",
                (unsigned long long)token_count, has_configs ? 1 : 0,
                has_probs ? "yes" : "no", prob_bytes);

        // Check if client wants binary streaming output.
        bool use_binary_stream = false;
        std::string accept_header = req.get_header_value("Accept");
        LOG_INF("Binary detection: Accept header = '%s'", accept_header.c_str());
        if (accept_header.find("application/vnd.ik-llama.binary+stream") != std::string::npos) {
            use_binary_stream = true;
            LOG_INF("Binary streaming: enabled");
        }

        try {
            std::vector<server_task> tasks;
            tasks.reserve(1);

            server_task task(SERVER_TASK_TYPE_COMPLETION);
            task.id = ctx_server.queue_tasks.get_new_id();
            task.index = 0;

            // Build tokens directly from raw data (no llama_tokenize call).
            task.tokens = server_tokens(raw_tokens, false);

            // slot_params has sensible defaults (stream=true, cache_prompt=true).
            // n_predict was already overridden by config overrides above if any were sent.
            // If not set (default -1), use a reasonable default to trigger generation.
            int32_t effective_n_predict = params.n_predict;
            if (effective_n_predict < 0) {
                effective_n_predict = 64;  // Default: generate up to 64 tokens
            }
            task.params.n_predict = effective_n_predict;
            task.params.n_probs = 1; // Enable token probabilities for binary streaming (so partial results include probs_output).

            const std::string fallback_model_name = get_model_name(ctx_server.params_base.model);
            task.data["model"] = fallback_model_name;
            task.data["stream"] = true;  // Binary endpoint streams partial results

            // Enable thinking mode for raw token input by configuring chat_parser_params.
            bool enable_thinking = (req_type == BINARY_CHUNK_THINKING_REQUEST);
            if (enable_thinking) {
                task.params.chat_parser_params.reasoning_format = COMMON_REASONING_FORMAT_DEEPSEEK;
                task.params.think_tokens.begin = "<think>";
                task.params.think_tokens.end = "</think>";
                task.params.think_tokens.exclude = false;  // Include thinking tokens in output.
            }

            tasks.push_back(std::move(task));

            // Post task and wait for results (reusing server_response_reader).
            // NOTE: rd->post_tasks() is called INSIDE the inference thread below, not here.
            // This allows handle_raw_tokens to return immediately after registering the chunked
            // content provider, so httplib can write response headers while inference runs in parallel.
            // rd must be a shared_ptr since both the handler and inference thread reference it.
            auto rd = std::make_shared<server_response_reader>(ctx_server);

            if (!use_binary_stream) {
                // Non-streaming JSON response path (fallback for clients that don't support binary streaming).
                auto all_results = rd->wait_for_all(req.is_connection_closed);
                if (all_results.is_terminated) return;
                if (all_results.error) {
                    res_err(res, format_error_response(all_results.error->to_json(), ERROR_TYPE_INVALID_REQUEST));
                    return;
                }

                json arr = json::array();
                for (auto& r : all_results.results) {
                    GGML_ASSERT(dynamic_cast<server_task_result_cmpl_final*>(r.get()) != nullptr);
                    arr.push_back(r->to_json());
                }
                res_ok(res, arr[0]);  // Single response
            } else {
                // v0.2 binary streaming path — use chunked content provider for incremental delivery.
                // Each StreamChunk is flushed immediately as it's generated, rather than buffered
                // and sent all at once at the end. This enables true low-latency streaming from
                // ik-llama to go-ikollama-server with no aggregation logic on this side.
                LOG_INF("v0.2 Binary streaming: entering chunked provider path, res.status=%d before", res.status);

                // Heap-allocate shared state so it persists beyond handle_raw_tokens scope.
                // The inference thread (detached) and chunked_provider callback both access this.
                struct StreamingState {
                    std::atomic<bool> generation_complete{false};
                    std::atomic<bool> client_disconnected{false};
                    bool config_reply_sent = false;

                    std::mutex chunks_mutex;
                    std::condition_variable chunks_cv;
                    std::vector<std::vector<uint8_t>> pending_chunks;

                    const std::chrono::steady_clock::time_point stream_start = std::chrono::steady_clock::now();

                    long log_ts() const {
                        return std::chrono::duration_cast<std::chrono::milliseconds>(
                            std::chrono::steady_clock::now() - stream_start).count();
                    }
                };
                auto state = std::make_shared<StreamingState>();

                // --- Register chunked content provider BEFORE inference starts. ---
                // This is critical: httplib can only invoke the provider callback AFTER handle_raw_tokens
                // returns (so it can write response headers first). We must register the provider NOW,
                // then run post_tasks + rd->next() on a separate thread so handle_raw_tokens can return
                // immediately. The provider callback blocks on chunks_cv.wait() until inference pushes chunks.
                // Capture state by VALUE so refcount stays >=1 even after handle_raw_tokens returns.
                auto chunked_provider = [&, state](size_t /*offset*/, httplib::DataSink &sink) -> bool {
                    LOG_INF("v0.2:[provider@%lums] provider callback invoked, checking queue", state->log_ts());

                    // Block until: (1) a chunk is available, OR (2) generation disconnected/completed AND queue drained.
                    std::unique_lock<std::mutex> lock(state->chunks_mutex);

                    auto should_stop = [&]{
                        // Allow draining remaining chunks even after disconnect.
                        if (!state->pending_chunks.empty()) return false;
                        if (state->client_disconnected.load()) return true;
                        if (state->generation_complete.load()) return true;
                        return false;
                    };

                    LOG_INF("v0.2:[provider@%lums] provider entering CV wait, pending_chunks.size()=%zu", state->log_ts(), state->pending_chunks.size());
                    state->chunks_cv.wait(lock, [&]{ return !state->pending_chunks.empty() || should_stop(); });
                    LOG_INF("v0.2:[provider@%lums] provider woken from CV wait, pending_chunks.size()=%zu gen_complete=%d client_disc=%d", state->log_ts(), state->pending_chunks.size(), state->generation_complete.load(), state->client_disconnected.load());

                    // If client disconnected AND queue is empty, stop sending.
                    if (state->client_disconnected.load() && state->pending_chunks.empty()) {
                        LOG_INF("v0.2:[provider@%lums] client disconnected + queue drained -> stopping", state->log_ts());
                        sink.done();  // Signal end of streaming to httplib.
                        return false;
                    }

                    if (state->pending_chunks.empty()) {
                        // Generation complete and no more chunks — end the stream normally.
                        LOG_INF("v0.2:[provider@%lums] generation_complete + empty queue -> returning false", state->log_ts());
                        sink.done();  // Signal end of streaming to httplib.
                        return false;
                    }

                    auto& chunk = state->pending_chunks.front();
                    bool wrote = sink.write(reinterpret_cast<const char*>(chunk.data()), chunk.size());
                    state->pending_chunks.erase(state->pending_chunks.begin());
                    LOG_INF("v0.2:[provider@%lums] wrote %zu bytes to socket (queue depth now %zu)", state->log_ts(), chunk.size(), state->pending_chunks.size());
                    return wrote;  // Return true if write succeeded, false otherwise.
                };

                auto on_complete = [&](bool success) {
                    LOG_INF("v0.2: chunked content provider completed (success=%d)", success);
                };
                res.set_chunked_content_provider("application/octet-stream", chunked_provider, on_complete);
                LOG_INF("v0.2: set_chunked_content_provider called, is_chunked=%d content_provider_=%p",
                        (int)res.is_chunked_content_provider_, res.content_provider_ ? (void*)1 : (void*)0);

                // Verify the response was set up correctly.
                LOG_INF("v0.2: response headers after set_chunked_content_provider:");
                for (auto& [key, val] : res.headers) {
                    LOG_INF("  %s: %s", key.c_str(), val.c_str());
                }

                // --- Send ConfigReply chunk to pending_chunks BEFORE starting inference thread. ---
                if (has_configs) {
                    std::map<uint8_t, uint32_t> echo_uint;
                    std::map<uint8_t, float>     echo_float;

                    for (auto& [k, v] : uint_configs) echo_uint[k] = v;
                    for (auto& [k, v] : float_configs) echo_float[k] = v;

                    // Re-apply to get normalized values.
                    struct slot_params sp2{};
                    sp2.n_predict = params.n_predict;
                    common_params_sampling sparams2{};
                    sparams2.temp = params.sparams.temp;
                    sparams2.top_p = params.sparams.top_p;
                    sparams2.tfs_z = params.sparams.tfs_z;
                    sparams2.typical_p = params.sparams.typical_p;
                    sparams2.penalty_repeat = params.sparams.penalty_repeat;
                    sparams2.penalty_freq = params.sparams.penalty_freq;
                    sparams2.penalty_present = params.sparams.penalty_present;

                    std::string dummy_err;
                    apply_config_overrides(echo_uint, echo_float, sparams2, sp2, dummy_err);

                    // Build ConfigReply chunk: [0x03][flags=0][count:u8=uint_count+float_count][configs...]
                    uint8_t reply_flags = 0x00;  // no encoding info in config reply.
                    std::vector<uint8_t> cfg_buf;
                    int total_cfgs = (int)echo_uint.size() + (int)echo_float.size();

                    // Write type + flags header.
                    cfg_buf.push_back(BINARY_CHUNK_CONFIG_REPLY);
                    cfg_buf.push_back(reply_flags);

                    // Count of config entries as u8 (reasonable for config count).
                    if (total_cfgs > 255) total_cfgs = 255;
                    cfg_buf.push_back((uint8_t)total_cfgs);

                    for (auto& [k, v] : echo_uint) {
                        uint8_t type_byte = k;
                        cfg_buf.push_back(type_byte);
                        uint32_t ule[4];
                        ule[0] = v & 0xFF; ule[1] = (v >> 8) & 0xFF;
                        ule[2] = (v >> 16) & 0xFF; ule[3] = (v >> 24) & 0xFF;
                        cfg_buf.insert(cfg_buf.end(), ule, ule + 4);
                    }
                    for (auto& [k, v] : echo_float) {
                        uint8_t type_byte = k;
                        cfg_buf.push_back(type_byte);
                        uint32_t fbits;
                        memcpy(&fbits, &v, sizeof(fbits));
                        cfg_buf.push_back(fbits & 0xFF);
                        cfg_buf.push_back((fbits >> 8) & 0xFF);
                        cfg_buf.push_back((fbits >> 16) & 0xFF);
                        cfg_buf.push_back((fbits >> 24) & 0xFF);
                    }

                    {
                        std::lock_guard<std::mutex> lock(state->chunks_mutex);
                        state->pending_chunks.push_back(std::move(cfg_buf));
                    }
                    state->chunks_cv.notify_one();  // wake provider — it's blocked waiting for data.
                    state->config_reply_sent = true;
                    LOG_INF("v0.2:[gen@%lums] ConfigReply pushed (%zu bytes, total_cfgs=%d)", state->log_ts(), cfg_buf.size(), total_cfgs);
                }

                // --- Critical fix: post_tasks synchronously, then run polling loop on separate thread. ---
                // The deadlock was caused by handle_raw_tokens blocking in rd->next() polling for up to ~68s,
                // preventing cpp-httplib from writing response headers (which only happens AFTER the handler returns).
                //
                // Fix: Call post_tasks() synchronously here (it returns quickly — actual inference runs on
                // server's update_slots thread). Then launch rd->next() polling on a SEPARATE thread so
                // handle_raw_tokens can return immediately. httplib writes headers, invokes the chunked
                // content provider callback in parallel with generation running on the background thread.
                //
                // CRITICAL: Capture rd by VALUE in the lambda (not reference) so it stays alive until the
                // detached thread completes. If captured by reference, rd would be destroyed when handle_raw_tokens
                // returns, calling stop() and removing all waiting tasks before inference even starts!
                LOG_INF("v0.2 binary: calling post_tasks synchronously to start inference");
                rd->post_tasks(std::move(tasks));

                // Launch polling loop on a separate thread so handle_raw_tokens can return immediately.
                // The chunked_provider callback blocks on chunks_cv.wait() until inference pushes chunks,
                // which happens in parallel on this background thread.
                // Move rd into the lambda to keep it alive until thread completes.
                // This prevents stop() from being called when handle_raw_tokens returns and destroys local rd.
                // Capture state by VALUE so refcount stays >=1 even after handle_raw_tokens returns.
                auto inference_thread = std::thread([&, rd = std::move(rd), state]( ) {
                    LOG_INF("v0.2: polling loop started on separate thread");

                    auto should_stop = []() -> bool { return false; };
                    int poll_count = 0;
                    const int max_polls = 1000; // Safety limit to prevent infinite loops

                    while (poll_count < max_polls) {
                        auto result = rd->next(should_stop);
                        if (!result) {
                            LOG_INF("v0.2: rd->next() returned nullptr after %d polls", poll_count);
                            break;
                        }

                        poll_count++;
                        bool is_partial = dynamic_cast<server_task_result_cmpl_partial*>(result.get()) != nullptr;
                        bool is_final = dynamic_cast<server_task_result_cmpl_final*>(result.get()) != nullptr;

                        if (result->is_stop()) {
                            LOG_INF("v0.2: received stop result, breaking after %d polls", poll_count);
                            break;
                        }
                        LOG_INF("v0.2 binary: received result #%d", poll_count);

                        if (is_partial) {
                            auto* partial = dynamic_cast<server_task_result_cmpl_partial*>(result.get());

                            // Collect tokens and probabilities.
                            std::vector<uint32_t> token_ids;
                            std::vector<double> probs;
                            for (const auto& prob : partial->probs_output) {
                                token_ids.push_back(prob.tok);
                                if (has_probs && prob.prob >= 0.0) {
                                    probs.push_back(prob.prob);
                                }
                            }

                            // Determine chunk type: both thinking and text use 0x04, differentiated by context.
                            uint8_t chunk_type = BINARY_CHUNK_TEXT_REPLY;
                            bool has_reasoning = false;
                            if (!partial->oaicompat_msg_diffs.empty()) {
                                for (const auto& diff : partial->oaicompat_msg_diffs) {
                                    if (!diff.reasoning_content_delta.empty()) {
                                        has_reasoning = true;
                                        break;
                                    }
                                }
                            }

                            // Get text delta.
                            std::string text_delta = partial->content;
                            if (!partial->oaicompat_msg_diffs.empty()) {
                                for (const auto& diff : partial->oaicompat_msg_diffs) {
                                    if (!diff.content_delta.empty()) {
                                        text_delta = diff.content_delta;
                                        break;
                                    }
                                }
                            }

                            // Build v0.2 chunk: [type][flags][count:auto][tokens:auto*count][probs?][text_len:u16][text]
                            std::vector<uint8_t> chunk_buf;

                            // Type byte (0x04 for both thinking and text reply).
                            chunk_buf.push_back(chunk_type);

                            // Flags byte with auto-detected encodings.
                            uint8_t count_enc_val = auto_detect_count_encoding(token_ids.size());
                            uint8_t token_enc_val = auto_detect_token_encoding(token_ids);
                            uint8_t prob_enc_val = has_probs ? (uint8_t)(prob_bytes == 1 ? 1 : prob_bytes == 2 ? 2 : 3) : 0;
                            uint8_t reply_flags = ((count_enc_val & 0x03)) |
                                                  ((token_enc_val & 0x03) << 2) |
                                                  ((prob_enc_val & 0x03) << 4);
                            chunk_buf.push_back(reply_flags);

                            // Count field (auto-width).
                            int cb = encoding_width_to_bytes(count_enc_val);
                            write_variable_uint_le_vec(chunk_buf, token_ids.size(), cb);

                            // Token IDs (auto-width).
                            int tb = encoding_width_to_bytes(token_enc_val);
                            for (uint32_t tok : token_ids) {
                                write_variable_uint_le_vec(chunk_buf, static_cast<uint64_t>(tok), tb);
                            }

                            // Probability pairs if requested.
                            if (has_probs && !probs.empty()) {
                                double scale = prob_to_scale(prob_bytes);
                                for (double p : probs) {
                                    uint64_t raw = static_cast<uint64_t>(std::min(p, 1.0) * scale);
                                    write_variable_uint_le_vec(chunk_buf, raw, prob_bytes);
                                }
                            }

                            // Text delta: u16 length + UTF-8 bytes.
                            uint16_t text_len = static_cast<uint16_t>(text_delta.size());
                            chunk_buf.push_back(text_len & 0xFF);
                            chunk_buf.push_back((text_len >> 8) & 0xFF);
                            if (!text_delta.empty()) {
                                chunk_buf.insert(chunk_buf.end(), text_delta.begin(), text_delta.end());
                            }

                            // Push to pending chunks for incremental streaming.
                            {
                                std::lock_guard<std::mutex> lock(state->chunks_mutex);
                                state->pending_chunks.push_back(std::move(chunk_buf));
                            }
                            state->chunks_cv.notify_one();  // wake provider immediately.

                            LOG_INF("v0.2:[gen@%lums] sent %s chunk: %zu tokens, %zu bytes text (queue depth now %zu)",
                                    state->log_ts(), has_reasoning ? "thinking" : "text", token_ids.size(), text_delta.size(), state->pending_chunks.size());

                        } else if (is_final) {
                            auto* final_res = dynamic_cast<server_task_result_cmpl_final*>(result.get());

                            // Build Finished chunk: [0x05][flags=0] + stop_reason(u8) + predicted(u16 LE) + evaluated(u16 LE) + text_len(u16 LE) + text.
                            std::vector<uint8_t> finished_buf;
                            finished_buf.push_back(BINARY_CHUNK_FINISHED);
                            finished_buf.push_back(0x00);  // flags = 0 for finished.

                            uint8_t stop_reason = 0x00;  // EndTurn default (exact reason not stored on final result).
                            finished_buf.push_back(stop_reason);

                            // Predicted count as u16 LE.
                            uint16_t pred_count = static_cast<uint16_t>(final_res->n_decoded);
                            finished_buf.push_back(pred_count & 0xFF);
                            finished_buf.push_back((pred_count >> 8) & 0xFF);

                            // Evaluated count as u16 LE.
                            uint16_t eval_count = static_cast<uint16_t>(final_res->n_prompt_tokens);
                            finished_buf.push_back(eval_count & 0xFF);
                            finished_buf.push_back((eval_count >> 8) & 0xFF);

                            // Text content: u16 length + UTF-8 bytes.
                            uint16_t text_len = static_cast<uint16_t>(final_res->content.size());
                            finished_buf.push_back(text_len & 0xFF);
                            finished_buf.push_back((text_len >> 8) & 0xFF);
                            if (!final_res->content.empty()) {
                                finished_buf.insert(finished_buf.end(), final_res->content.begin(), final_res->content.end());
                            }

                            // Push finished chunk to pending chunks and signal completion.
                            {
                                std::lock_guard<std::mutex> lock(state->chunks_mutex);
                                state->pending_chunks.push_back(std::move(finished_buf));
                            }
                            state->generation_complete.store(true);
                            state->chunks_cv.notify_one();  // wake provider — it will see empty queue + done flag and return false.

                            LOG_INF("v0.2:[gen@%lums] Finished chunk pushed (%zu bytes, stop=%d pred=%d eval=%d)", state->log_ts(), finished_buf.size(), stop_reason, pred_count, eval_count);
                        } else {
                            LOG_INF("v0.2 binary streaming: unknown result type, skipping\n");
                        }
                    }

                    // Generation loop exited (normal completion OR client disconnect).
                    fprintf(stderr, "DEBUG POLLING_THREAD: polling thread exiting after %d polls\n", poll_count);
                });

                // Detach the inference thread — it will complete on its own and push all chunks.
                // handle_raw_tokens returns immediately so httplib can write headers and invoke provider callback.
                inference_thread.detach();
            }
        } catch (const std::exception& e) {
            // For errors during task setup, use standard JSON error response.
            if (!use_binary_stream) {
                res_err(res, format_error_response(e.what(), ERROR_TYPE_INVALID_REQUEST));
            } else {
                // Write error chunk in v0.2 format: [0xFF][flags=0][code:u8][text_len:u16 LE][text].
                std::vector<uint8_t> err_buf;
                err_buf.push_back(BINARY_CHUNK_ERROR);
                err_buf.push_back(0x00);  // flags.
                err_buf.push_back(ERR_INTERNAL);  // error code.
                uint16_t msg_len = static_cast<uint16_t>(strlen(e.what()));
                err_buf.push_back(msg_len & 0xFF);
                err_buf.push_back((msg_len >> 8) & 0xFF);
                if (msg_len > 0) {
                    err_buf.insert(err_buf.end(), e.what(), e.what() + msg_len);
                }
                res.set_content(reinterpret_cast<const char*>(err_buf.data()), err_buf.size(), "application/octet-stream");
            }
        }
    };

    const auto handle_completions_oai = [&ctx_server, &handle_completions_impl](const httplib::Request& req, httplib::Response& res) {
        log_prompt(ctx_server.params_base, json::parse(req.body));
        auto body = json::parse(req.body);
        json data = oaicompat_chat_params_parse(body);
        std::vector<raw_buffer> files; // dummy
        handle_completions_impl(
            SERVER_TASK_TYPE_COMPLETION,
            data,
            files,
            req.is_connection_closed,
            res,
            OAICOMPAT_TYPE_COMPLETION);
    };

    const auto handle_models = [&params, &model_meta](const httplib::Request & req, httplib::Response & res) {
        json codex_model = {
            {"slug", params.model_alias},
            {"display_name", params.model_alias},
            {"description", nullptr},
            {"default_reasoning_level", nullptr},
            {"supported_reasoning_levels", json::array()},
            {"shell_type", "default"},
            {"visibility", "list"},
            {"supported_in_api", true},
            {"priority", 0},
            {"additional_speed_tiers", json::array()},
            {"service_tiers", json::array()},
            {"default_service_tier", nullptr},
            {"availability_nux", nullptr},
            {"upgrade", nullptr},
            {"base_instructions", ""},
            {"model_messages", nullptr},
            {"supports_reasoning_summaries", false},
            {"default_reasoning_summary", "auto"},
            {"support_verbosity", false},
            {"default_verbosity", nullptr},
            {"apply_patch_tool_type", nullptr},
            {"web_search_tool_type", "text"},
            {"truncation_policy", {
                {"mode", "tokens"},
                {"limit", params.n_ctx},
            }},
            {"supports_parallel_tool_calls", false},
            {"supports_image_detail_original", false},
            {"context_window", params.n_ctx},
            {"max_context_window", params.n_ctx},
            {"auto_compact_token_limit", (params.n_ctx * 9) / 10},
            {"effective_context_window_percent", 95},
            {"experimental_supported_tools", json::array()},
            {"input_modalities", json::array({"text"})},
            {"supports_search_tool", false},
            {"use_responses_lite", false},
            {"auto_review_model_override", nullptr},
            {"tool_mode", nullptr},
            {"multi_agent_version", nullptr},
        };

        json models = {
            {"object", "list"},
            {"data", {
                 {
                     {"id",       params.model_alias},
                     {"object",   "model"},
                     {"created",  std::time(0)},
                     {"owned_by", "llamacpp"},
                     {"meta",     model_meta},
                     {"max_model_len", params.n_ctx}, //vllm specs
                 },
             }},
            {"models", json::array({codex_model})},
        };

        res.set_content(models.dump(), "application/json; charset=utf-8");
    };



    const auto handle_chat_completions = [&ctx_server, &params, &handle_completions_impl](const httplib::Request & req, httplib::Response & res) {
        log_prompt(ctx_server.params_base, json::parse(req.body));
        auto body = json::parse(req.body);
        std::vector<raw_buffer> files;
        json data = oaicompat_chat_params_parse(body, ctx_server.chat_params, files);
        handle_completions_impl(
            SERVER_TASK_TYPE_COMPLETION,
            data,
            files,
            req.is_connection_closed,
            res,
            OAICOMPAT_TYPE_CHAT);
    };

    const auto handle_responses = [&ctx_server, &handle_completions_impl](const httplib::Request & req, httplib::Response & res) {
        log_prompt(ctx_server.params_base, json::parse(req.body));
        auto body = json::parse(req.body);
        std::vector<raw_buffer> files;
        json body_parsed = server_chat_convert_responses_to_chatcmpl(body);
        json data = oaicompat_chat_params_parse(body_parsed, ctx_server.chat_params, files);
        handle_completions_impl(
            SERVER_TASK_TYPE_COMPLETION,
            data,
            files,
            req.is_connection_closed,
            res,
            OAICOMPAT_TYPE_RESP);
    };

    const auto handle_anthropic_messages = [&ctx_server, &handle_completions_impl](const httplib::Request & req, httplib::Response & res) {
        std::vector<raw_buffer> files;
        log_prompt(ctx_server.params_base, json::parse(req.body));
        json body = server_chat_convert_anthropic_to_oai(json::parse(req.body));
        LOG_INF("%s\n", "Request converted: Anthropic -> OpenAI Chat Completions");
        LOG_INF("converted request: %s\n", body.dump().c_str());
        json body_parsed = oaicompat_chat_params_parse(
            body,
            ctx_server.chat_params,
            files);
        return handle_completions_impl(
            SERVER_TASK_TYPE_COMPLETION,
            body_parsed,
            files,
            req.is_connection_closed,
            res,
            OAICOMPAT_TYPE_ANTHROPIC);
    };

    const auto handle_anthropic_count_tokens = [&ctx_server, &handle_completions_impl](const httplib::Request & req, httplib::Response & res) {
        std::vector<raw_buffer> files;
        log_prompt(ctx_server.params_base, json::parse(req.body));
        json body = server_chat_convert_anthropic_to_oai(json::parse(req.body));
        LOG_INF("%s\n", "Request converted: Anthropic -> OpenAI Chat Completions");
        LOG_INF("converted request: %s\n", body.dump().c_str());
        json body_parsed = oaicompat_chat_params_parse(
            body,
            ctx_server.chat_params,
            files);
        json prompt = body_parsed.at("prompt");
        llama_tokens tokens = tokenize_mixed(llama_get_vocab(ctx_server.ctx), prompt, true, true);
        res_ok(res, { {"input_tokens", static_cast<int>(tokens.size())} });
        return res;
    };

    // same with handle_chat_completions, but without inference part
    const auto handle_apply_template = [&ctx_server, &params](const httplib::Request& req, httplib::Response& res) {
        log_prompt(ctx_server.params_base, json::parse(req.body));
        auto body = json::parse(req.body);
        std::vector<raw_buffer> files; // dummy, unused
        json data = oaicompat_chat_params_parse(body,ctx_server.chat_params, files);
        res_ok(res, { { "prompt", std::move(data.at("prompt")) } });
    };

    const auto handle_infill = [&ctx_server, &handle_completions_impl](const httplib::Request & req, httplib::Response & res) {
        log_prompt(ctx_server.params_base, json::parse(req.body));
        json data = json::parse(req.body);
        //avoid double submits
        //const int id_task = ctx_server.queue_tasks.get_new_id();
        //server_tokens token; // dummy tokens
        //ctx_server.queue_results.add_waiting_task_id(id_task);
        //ctx_server.request_completion(id_task, -1, data, true, false, token);
        std::vector<raw_buffer> files; // dummy
        handle_completions_impl(
            SERVER_TASK_TYPE_INFILL,
            data,
            files,
            req.is_connection_closed,
            res,
            OAICOMPAT_TYPE_NONE); // infill is not OAI compatible
    };

    const auto handle_tokenize = [&ctx_server](const httplib::Request & req, httplib::Response & res) {
        const json body = json::parse(req.body);

        std::vector<llama_token> tokens;
        if (body.count("content") != 0) {
            const bool add_special = json_value(body, "add_special", false);
            tokens = ctx_server.tokenize(body.at("content"), add_special);
        }
        const json data = format_tokenizer_response(tokens);
        return res.set_content(data.dump(), "application/json; charset=utf-8");
    };

    const auto handle_detokenize = [&ctx_server](const httplib::Request & req, httplib::Response & res) {
        const json body = json::parse(req.body);

        std::string content;
        if (body.count("tokens") != 0) {
            const std::vector<llama_token> tokens = body.at("tokens");
            content = tokens_to_str(ctx_server.ctx, tokens);
        }

        const json data = format_detokenized_response(content);
        return res.set_content(data.dump(), "application/json; charset=utf-8");
    };

    const auto handle_embeddings_impl = [&ctx_server](const httplib::Request& req, httplib::Response& res, oaicompat_type oaicompat) {
        if (!ctx_server.params_base.embedding) {
            res_err(res, format_error_response("This server does not support embeddings. Start it with `--embeddings`", ERROR_TYPE_NOT_SUPPORTED));
            return;
        }

        if (oaicompat != OAICOMPAT_TYPE_NONE && llama_pooling_type(ctx_server.ctx) == LLAMA_POOLING_TYPE_NONE) {
            res_err(res, format_error_response("Pooling type 'none' is not OAI compatible. Please use a different pooling type", ERROR_TYPE_INVALID_REQUEST));
            return;
        }

        const json body = json::parse(req.body);

        // for the shape of input/content, see tokenize_input_prompts()
        json prompt;
        if (body.count("input") != 0) {
            prompt = body.at("input");
        }
        else if (body.contains("content")) {
            oaicompat = OAICOMPAT_TYPE_NONE; // "content" field is not OAI compatible
            prompt = body.at("content");
        }
        else {
            res_err(res, format_error_response("\"input\" or \"content\" must be provided", ERROR_TYPE_INVALID_REQUEST));
            return;
        }

        bool use_base64 = false;
        if (body.count("encoding_format") != 0) {
            const std::string& format = body.at("encoding_format");
            if (format == "base64") {
                use_base64 = true;
            }
            else if (format != "float") {
                res_err(res, format_error_response("The format to return the embeddings in. Can be either float or base64", ERROR_TYPE_INVALID_REQUEST));
                return;
            }
        }
        auto vocab = llama_get_vocab(ctx_server.ctx);
        auto tokenized_prompts = tokenize_input_prompts(vocab, ctx_server.mctx, prompt, true, true);
        for (const auto& tokens : tokenized_prompts) {
            // this check is necessary for models that do not add BOS token to the input
            if (tokens.empty()) {
                res_err(res, format_error_response("Input content cannot be empty", ERROR_TYPE_INVALID_REQUEST));
                return;
            }
        }

        int embd_normalize = 2; // default to Euclidean/L2 norm
        if (body.count("embd_normalize") != 0) {
            embd_normalize = body.at("embd_normalize");
            if (llama_pooling_type(ctx_server.ctx) == LLAMA_POOLING_TYPE_NONE) {
                LOG_INF("embd_normalize is not supported by pooling type %d, ignoring it\n", llama_pooling_type(ctx_server.ctx));
            }
        }

        // create and queue the task
        json responses = json::array();
        server_response_reader rd(ctx_server);
        {
            std::vector<server_task> tasks;
            for (size_t i = 0; i < tokenized_prompts.size(); i++) {
                server_task task = server_task(SERVER_TASK_TYPE_EMBEDDING);

                task.id = ctx_server.queue_tasks.get_new_id();
                task.index = i;
                task.tokens = std::move(tokenized_prompts[i]);

                // OAI-compat
                task.params.oaicompat = oaicompat;
                task.params.embd_normalize = embd_normalize;
                task.embedding = true; // probably not needed
                tasks.push_back(std::move(task));
            }
            rd.post_tasks(std::move(tasks));
        }

        // wait for the results
        auto all_results = rd.wait_for_all(req.is_connection_closed);

        // collect results
        if (all_results.is_terminated) {
            if (rd.any_task_on_slot()) llama_decode_stop(); // cancel-cascade fix: stop only if OUR task is the active decode
            return; // connection is closed
        }
        else if (all_results.error) {
            res_err(res, all_results.error->to_json());
            return;
        }
        else {
            for (auto& res : all_results.results) {
                GGML_ASSERT(dynamic_cast<server_task_result_embd*>(res.get()) != nullptr);
                responses.push_back(res->to_json());
            }
        }

        // write JSON response
        json root = oaicompat == OAICOMPAT_TYPE_EMBEDDING
            ? format_embeddings_response_oaicompat(body, responses, use_base64)
            : json(responses);
        res_ok(res, root);

    };

    const auto handle_embeddings = [&ctx_server, &handle_embeddings_impl](const httplib::Request& req, httplib::Response& res) {
        log_prompt(ctx_server.params_base, json::parse(req.body));
        handle_embeddings_impl(req, res, OAICOMPAT_TYPE_NONE);
    };

    const auto handle_embeddings_oai = [&ctx_server, &handle_embeddings_impl](const httplib::Request& req, httplib::Response& res) {
        log_prompt(ctx_server.params_base, json::parse(req.body));
        handle_embeddings_impl(req, res, OAICOMPAT_TYPE_EMBEDDING);
    };


    const auto handle_lora_adapters_list = [&](const httplib::Request & req, httplib::Response & res) {
        json result = json::array();
        for (size_t i = 0; i < ctx_server.lora_adapters.size(); ++i) {
            auto & la = ctx_server.lora_adapters[i];
            result.push_back({
                {"id", i},
                {"path", la.path},
                {"scale", la.scale},
            });
        }
        res.set_content(result.dump(), "application/json");
        res.status = 200; // HTTP OK
    };


    const auto handle_lora_adapters_apply = [&](const httplib::Request & req, httplib::Response & res) {
        log_prompt(ctx_server.params_base, json::parse(req.body));
        const std::vector<json> body = json::parse(req.body);
        int max_idx = ctx_server.lora_adapters.size();

        // clear existing value
        for (auto & la : ctx_server.lora_adapters) {
            la.scale = 0.0f;
        }

        // set value
        for (auto entry : body) {
            int id      = entry.at("id");
            float scale = entry.at("scale");
            if (0 <= id && id < max_idx) {
                ctx_server.lora_adapters[id].scale = scale;
            } else {
                throw std::runtime_error("invalid adapter id");
            }
        }

        server_task task;
        task.type = SERVER_TASK_TYPE_SET_LORA;
        const int id_task = ctx_server.queue_tasks.post(std::move(task));
        ctx_server.queue_results.add_waiting_task_id(id_task);

        server_task_result result = ctx_server.queue_results.recv(id_task);
        ctx_server.queue_results.remove_waiting_task_id(id_task);

        res.set_content(result.data.dump(), "application/json");
        res.status = 200; // HTTP OK
    };

    // Control vector handlers
    const auto handle_control_vectors_list = [&](const httplib::Request & req, httplib::Response & res) {
        json result = json::array();
        for (size_t i = 0; i < ctx_server.control_vectors.size(); ++i) {
            auto & cv = ctx_server.control_vectors[i];
            result.push_back({
                {"id", i},
                {"path", cv.path},
                {"scale", cv.scale},
                {"layer_start", cv.layer_start},
                {"layer_end", cv.layer_end},
                {"applied", cv.applied},
            });
        }
        res.set_content(result.dump(), "application/json");
        res.status = 200; // HTTP OK
    };

    const auto handle_control_vectors_load = [&](const httplib::Request & req, httplib::Response & res) {
        const json body = json::parse(req.body);

        server_task task;
        task.type = SERVER_TASK_TYPE_LOAD_CONTROL_VECTOR;
        task.data = body;

        const int id_task = ctx_server.queue_tasks.post(std::move(task));
        ctx_server.queue_results.add_waiting_task_id(id_task);

        server_task_result result = ctx_server.queue_results.recv(id_task);
        ctx_server.queue_results.remove_waiting_task_id(id_task);

        res.set_content(result.data.dump(), "application/json");
        res.status = result.error ? 400 : 200;
    };

    const auto handle_control_vectors_unload = [&](const httplib::Request & req, httplib::Response & res) {
        const json body = json::parse(req.body);

        server_task task;
        task.type = SERVER_TASK_TYPE_UNLOAD_CONTROL_VECTOR;
        task.data = body;

        const int id_task = ctx_server.queue_tasks.post(std::move(task));
        ctx_server.queue_results.add_waiting_task_id(id_task);

        server_task_result result = ctx_server.queue_results.recv(id_task);
        ctx_server.queue_results.remove_waiting_task_id(id_task);

        res.set_content(result.data.dump(), "application/json");
        res.status = result.error ? 400 : 200;
    };

    const auto handle_control_vectors_apply = [&](const httplib::Request & req, httplib::Response & res) {
        const std::vector<json> body = json::parse(req.body);
        int max_idx = ctx_server.control_vectors.size();

        // Update scales for existing control vectors
        for (auto & cv : ctx_server.control_vectors) {
            cv.scale = 0.0f;  // Reset all scales first
        }

        // Set new scales
        for (auto entry : body) {
            int id = entry.at("id");
            float scale = entry.at("scale");
            if (0 <= id && id < max_idx) {
                ctx_server.control_vectors[id].scale = scale;

                // Optionally update layer range
                if (entry.contains("layer_start")) {
                    ctx_server.control_vectors[id].layer_start = entry.at("layer_start");
                }
                if (entry.contains("layer_end")) {
                    ctx_server.control_vectors[id].layer_end = entry.at("layer_end");
                }
            } else {
                res.set_content(json{{ "success", false }, { "error", "Invalid control vector id" }}.dump(), "application/json");
                res.status = 400;
                return;
            }
        }

        server_task task;
        task.type = SERVER_TASK_TYPE_SET_CONTROL_VECTOR;

        const int id_task = ctx_server.queue_tasks.post(std::move(task));
        ctx_server.queue_results.add_waiting_task_id(id_task);

        server_task_result result = ctx_server.queue_results.recv(id_task);
        ctx_server.queue_results.remove_waiting_task_id(id_task);

        res.set_content(result.data.dump(), "application/json");
        res.status = result.error ? 400 : 200;
    };

    const auto list_saved_prompts = [&ctx_server, &params](const httplib::Request& req, httplib::Response& res) {
        json response = json::array();

        try {
            for (const auto& entry : fs::directory_iterator(params.slot_save_path)) {
                if (!entry.is_regular_file() || entry.file_size() < 12) {
                    continue;
                }

                std::ifstream file(entry.path(), std::ios::binary);
                if (!file) continue;

                uint32_t magic, version, n_token_count;
                file.read(reinterpret_cast<char*>(&magic), sizeof(magic));
                file.read(reinterpret_cast<char*>(&version), sizeof(version));
                file.read(reinterpret_cast<char*>(&n_token_count), sizeof(n_token_count));

                if (magic != LLAMA_STATE_SEQ_MAGIC ||
                    version != LLAMA_STATE_SEQ_VERSION ||
                    entry.file_size() < (12 + (n_token_count * sizeof(llama_token)))) {
                    continue;
                }

                std::vector<llama_token> tokens(n_token_count);
                file.read(reinterpret_cast<char*>(tokens.data()), tokens.size() * sizeof(llama_token));

                //C++17 is not modern enough to have a nice and portable way to get the mtime of a file
                //so the following seems to be needed
                auto ftime = fs::last_write_time(entry.path());
                auto system_time = std::chrono::time_point_cast<std::chrono::system_clock::duration>(
                    ftime - fs::file_time_type::clock::now() + std::chrono::system_clock::now()
                );
                std::time_t c_time = std::chrono::system_clock::to_time_t(system_time);
                std::tm tm_struct;
                #if defined(_WIN32)
                localtime_s(&tm_struct, &c_time);
                #else
                localtime_r(&c_time, &tm_struct);
                #endif
                std::ostringstream oss;
                oss << std::put_time(&tm_struct, "%Y-%m-%d %H:%M:%S");
                auto str_time = oss.str();


                response.push_back({
                    {"filename", entry.path().filename().string()},
                    {"filesize", entry.file_size()},
                    {"mtime", str_time},
                    {"token_count", n_token_count},
                    {"prompt", tokens_to_str(ctx_server.ctx, tokens)}
                });
            }
        } catch (const std::exception& e) {
            res.status = 500;
            response = {{"error", e.what()}};
        }
        res.set_content(response.dump(), "application/json; charset=utf-8");
    };

    const auto list_slot_prompts = [&ctx_server, &params](const httplib::Request& req, httplib::Response& res) {
        json response = json::array();
        for (server_slot & slot : ctx_server.slots) {
            response.push_back({
                {"slot_id", slot.id},
                {"token_count", slot.cache_tokens.size()},
                {"prompt", slot.cache_tokens.detokenize(ctx_server.ctx, true) }
            });
        }
        res.set_content(response.dump(), "application/json; charset=utf-8");
    };


    const auto delete_saved_prompt = [&ctx_server, &params](const httplib::Request& req, httplib::Response& res)-> void {
        json response;
        namespace fs = std::filesystem;

        try {
            const json body = json::parse(req.body);
            const std::string filename_str = body.at("filename");

            // prevent directory traversal attacks
            if (filename_str.find("..") != std::string::npos || filename_str.find('/') != std::string::npos || filename_str.find('\\') != std::string::npos) {
                res.status = 400;
                response = {{"error", "Invalid filename format."}};
                res.set_content(response.dump(), "application/json; charset=utf-8");
                return;
            }

            const fs::path file_to_delete = fs::path(params.slot_save_path) / fs::path(filename_str);

            if (!fs::exists(file_to_delete) || !fs::is_regular_file(file_to_delete)) {
                res.status = 404;
                response = {{"error", "File not found."}};
                res.set_content(response.dump(), "application/json; charset=utf-8");
                return;
            }

            if (fs::remove(file_to_delete)) {
                response = {
                    {"status", "deleted"},
                    {"filename", filename_str}
                };
            } else {
                res.status = 500;
                response = {{"error", "Failed to delete the file."}};
            }
        } catch (const json::parse_error& e) {
            res.status = 400;
            response = {{"error", "Invalid JSON request body."}};
        } catch (const json::out_of_range& e) {
            res.status = 400;
            response = {{"error", "Missing 'filename' key in request body."}};
        } catch (const std::exception& e) {
            res.status = 500;
            response = {{"error", e.what()}};
        }
        res.set_content(response.dump(), "application/json; charset=utf-8");
    };

    const auto rename_saved_prompt = [&ctx_server, &params](const httplib::Request& req, httplib::Response& res)-> void {
        json response;
        namespace fs = std::filesystem;

        try {
            const json body = json::parse(req.body);
            const std::string old_filename_str = body.at("old_filename");
            const std::string new_filename_str = body.at("new_filename");

            if (old_filename_str.find("..") != std::string::npos || old_filename_str.find_first_of("/\\") != std::string::npos ||
                new_filename_str.find("..") != std::string::npos || new_filename_str.find_first_of("/\\") != std::string::npos) {
                res.status = 400;
                response = {{"error", "Invalid filename format."}};
                res.set_content(response.dump(), "application/json; charset=utf-8");
                return;
            }

            const fs::path old_path = fs::path(params.slot_save_path) / old_filename_str;
            const fs::path new_path = fs::path(params.slot_save_path) / new_filename_str;

            if (!fs::exists(old_path) || !fs::is_regular_file(old_path)) {
                res.status = 404;
                response = {{"error", "Source file not found."}};
                res.set_content(response.dump(), "application/json; charset=utf-8");
                return;
            }

            if (fs::exists(new_path)) {
                res.status = 409;
                response = {{"error", "Destination filename already exists."}};
                res.set_content(response.dump(), "application/json; charset=utf-8");
                return;
            }

            std::error_code ec;
            fs::rename(old_path, new_path, ec);

            if (ec) {
                res.status = 500;
                response = {{"error", "Failed to rename file: " + ec.message()}};
            } else {
                response = {
                    {"status", "renamed"},
                    {"old_filename", old_filename_str},
                    {"new_filename", new_filename_str}
                };
            }

        } catch (const json::parse_error& e) {
            res.status = 400;
            response = {{"error", "Invalid JSON request body."}};
        } catch (const json::out_of_range& e) {
            res.status = 400;
            response = {{"error", "Missing 'old_filename' or 'new_filename' in request body."}};
        } catch (const std::exception& e) {
            res.status = 500;
            response = {{"error", e.what()}};
        }

        res.set_content(response.dump(), "application/json; charset=utf-8");
    };

    auto handle_static_file = [](unsigned char * content, size_t len, const char * mime_type) {
        return [content, len, mime_type](const httplib::Request &, httplib::Response & res) {
            res.set_content(reinterpret_cast<const char*>(content), len, mime_type);
            return false;
        };
    };
#ifdef SQLITE3_MODERN_CPP_SUPPORT
    const auto handle_version = [&params, sqlite_extension_loaded](const httplib::Request&, httplib::Response& res) {
        res.set_content(
            json{{"version", 4},
            {"features", {{"sql", !params.sql_save_file.empty()}, {"zstd_compression", sqlite_extension_loaded}}}}.dump(),
            "application/json"
        );
    };
#else
    const auto handle_version = [](const httplib::Request&, httplib::Response& res)-> void {
        res.set_content(
             json{{"version", 4},
             {"features", {{"sql", false}, {"zstd_compression", false}}}}.dump(),
             "application/json"
        );
    };
#endif

#ifdef SQLITE3_MODERN_CPP_SUPPORT
    auto db_handler = [db_handle](auto func) {
        return [func, db_handle](const httplib::Request& req, httplib::Response& res) {
            res.set_header("Access-Control-Allow-Origin", "*");
	    try {
                const json body = !req.body.empty() ? json::parse(req.body) : json::object();
                func(*db_handle, body, req, res);
            } catch(const std::exception& e) {
                res.status = 500;
                res.set_content(
                    json{{"ok", false}, {"message", e.what()}}.dump(),
                    "application/json"
                );
            }
        };
    };
#else
    auto db_handler = [db_handle](auto func) {
        return [func, db_handle](const httplib::Request& req, httplib::Response& res) {
            res.set_header("Access-Control-Allow-Origin", "*");
            res.status = 500;
            res.set_content(
                json{{"ok", false}, {"message", "Sqlite3 support was not enabled. Recompile with '-DLLAMA_SERVER_SQLITE3=ON'"}}.dump(),
                "application/json"
            );
        };
    };
#endif

    const auto normalize_store_name = [](const std::string& storeName) {
        if(storeName.empty()) return std::string("sessions");

        std::string normalized;
        normalized.reserve(storeName.size());

        for(char c : storeName) {
            if(std::isalpha(static_cast<unsigned char>(c))) {
                normalized.push_back(std::tolower(static_cast<unsigned char>(c)));
            }
        }

        return normalized.empty() ? "sessions" : normalized;
    };

    const auto get_key_string = [](const json& j) {
        return j.is_string() ? j.get<std::string>() : j.dump();
    };


    const auto handle_load = db_handler([normalize_store_name, get_key_string](auto& db, const json& body, auto&, auto& res) {
        std::string data;
	const std::string store = normalize_store_name(body["storeName"]);
	db.db << "SELECT data FROM " + store + " WHERE key = ?" << get_key_string(body["key"]) >> data;
	if(data.empty()) {
            res.status = 404;
            res.set_content(json{{"ok", false}, {"message", "Key not found"}}.dump(), "application/json");
        } else {
            json response{{"ok", true}};
	    response["result"] = (store == "names") ? json(data) : json::parse(data);
            res.set_content(response.dump(), "application/json");
        }
    });

    const auto handle_save = db_handler([normalize_store_name, get_key_string](auto& db, const json& body, auto&, auto& res) {
        const std::string store = normalize_store_name(body["storeName"]);
        const std::string data = (store == "names") ? body["data"].get<std::string>() : body["data"].dump();
        db.db << "INSERT OR REPLACE INTO " + store + " (key, data) VALUES (?, ?)" << get_key_string(body["key"]) << data;
        res.set_content(json{{"ok", true}, {"result", "Data saved successfully"}}.dump(), "application/json");
    });

    const auto handle_rename = db_handler([get_key_string](auto& db, const json& body, auto&, auto& res) {
        db.db << "UPDATE names SET data = ? WHERE key = ?"
            << body["newName"].get<std::string>()
            << get_key_string(body["key"]);
        res.set_content(json{{"ok", true}, {"result", "Session renamed successfully"}}.dump(), "application/json");
    });

    const auto handle_all = db_handler([normalize_store_name](auto& db, const json& body, auto&, auto& res) {
        json result = json::object();
        db.db << "SELECT key, data FROM " + normalize_store_name(body["storeName"]) >>
            [&](const std::string& key, const std::string& data) {
                result[key] = json::parse(data);
            };
        res.set_content(json{{"ok", true}, {"result", result}}.dump(), "application/json");
    });

    const auto handle_sessions = db_handler([](auto& db, const json& body, auto&, auto& res) {
        json result = json::object();
        db.db << "SELECT key, data FROM names" >> [&](const std::string& key, const std::string& data) {
            result[key] = data;
        };
        res.set_content(json{{"ok", true}, {"result", result}}.dump(), "application/json");
    });

    const auto handle_delete = db_handler([normalize_store_name, get_key_string](auto& db, const json& body, auto&, auto& res) {
        db.db << "DELETE FROM " + normalize_store_name(body["storeName"]) + " WHERE key = ?"
            << get_key_string(body["key"]);
        res.set_content(json{{"ok", true}, {"result", "Session deleted successfully"}}.dump(), "application/json");
    });

    const auto handle_vacuum = db_handler([](auto& db, const json& body, auto&, auto& res) {
        json result = json::object();
        db.db << "VACUUM";
        res.set_content(json{"ok", true}.dump(), "application/json");
    });

    const auto handle_zstd_get_configs = db_handler([](auto& db, const json& body, auto&, auto& res) {
        json result = json::object();
        db.db << "SELECT id, config FROM _zstd_configs" >> [&](const std::string id, const std::string& config) {
            result[id] = config;
        };
        res.set_content(json{{"ok", true}, {"configs", result}}.dump(), "application/json");
    });

    const auto handle_zstd_maintenance = db_handler([](auto& db, const json& body, auto&, auto& res) {
        std::string data;
        if (body["duration"].is_null()) {
            db.db << "select zstd_incremental_maintenance(?, ?)" <<  nullptr << body["db_load"].get<double>() >> data;
        }
	else {
            db.db << "select zstd_incremental_maintenance(?, ?)" << body["duration"].get<double>() << body["db_load"].get<double>() >> data;
        }
        json response{{"ok", true}};
        response["result"] = json::parse(data);
        res.set_content(response.dump(), "application/json");
    });

    const auto handle_zstd_enable = db_handler([](auto& db, const json& body, auto&, auto& res) {
        db.db << "select zstd_enable_transparent('{\"table\": \"" + body["table"].get<std::string>() + "\",\"column\": \"" + body["column"].get<std::string>() + "\", \"compression_level\": " + std::to_string(body["compression_level"].get<int>()) + ", \"dict_chooser\": \"''a''\", \"train_dict_samples_ratio\": " + std::to_string(body["train_dict_samples_ratio"].get<int>()) + "}')";
        res.set_content(json{"ok", true}.dump(), "application/json");
    });

    const auto handle_zstd_config_update = db_handler([](auto& db, const json& body, auto&, auto& res) {
        std::string patch_json = "{\"compression_level\": " + std::to_string(body["compression_level"].get<int>()) + ", \"train_dict_samples_ratio\": " + std::to_string(body["train_dict_samples_ratio"].get<int>()) + "}";
        db.db << "update _zstd_configs set config = json_patch(config, '" + patch_json + "')";
        res.set_content(json{{"ok", true}}.dump(), "application/json");
    });

    //
    // Router
    //
    if (params.webui == COMMON_WEBUI_NONE) {
        LLAMA_LOG_INFO("Web UI is disabled\n");
    }
    else {
        // register static assets routes
        if (!params.public_path.empty()) {
            // Set the base directory for serving static files
            svr->set_base_dir(params.public_path);
        }

        {
            // register static assets routes
            if (!params.public_path.empty()) {
                // Set the base directory for serving static files
                bool is_found = svr->set_mount_point("/", params.public_path);
                if (!is_found) {
                    GGML_ABORT("%s: static assets path not found: %s\n", __func__, params.public_path.c_str());
                    return 1;
                }
            }
            else {

                // using embedded static index.html
                svr->Get("/", [params](const httplib::Request& req, httplib::Response& res) {
                    if (req.get_header_value("Accept-Encoding").find("gzip") == std::string::npos) {
                        res.set_content("Error: gzip is not supported by this browser", "text/plain");
                    }
                    else {
                        res.set_header("Content-Encoding", "gzip");
                        // COEP and COOP headers, required by pyodide (python interpreter)
                        res.set_header("Cross-Origin-Embedder-Policy", "require-corp");
                        res.set_header("Cross-Origin-Opener-Policy", "same-origin");
                        if (params.webui == COMMON_WEBUI_AUTO) {
                            res.set_content(reinterpret_cast<const char*>(index_html_gz), index_html_gz_len, "text/html; charset=utf-8");
                        }
                        else if (params.webui == COMMON_WEBUI_LLAMACPP) {
                            res.set_content(reinterpret_cast<const char*>(index_llamacpp_html_gz), index_llamacpp_html_gz_len, "text/html; charset=utf-8");
                        }
                        else {
                            res.set_content(reinterpret_cast<const char*>(index_html_gz), index_html_gz_len, "text/html; charset=utf-8");
                        }
                    }
                    return false;
                    });
            }
        }
    }
    // register API routes
    svr->Get ("/health",              handle_health);
    svr->Get ("/metrics",             handle_metrics);
    svr->Get ("/props",               handle_props);
    svr->Get("/v1/props",             handle_props_simple);
    svr->Get ("/v1/models",           handle_models);
    svr->Get ("/models",              handle_models);
    svr->Post("/completion",          handle_completions); // legacy
    svr->Post("/completions", handle_completions); // legacy
    svr->Post("/v1/completions",     handle_completions_oai);
    svr->Post("/api/raw_tokens",     handle_raw_tokens);  // Binary token input (no JSON parsing)
    svr->Post("/chat/completions",    handle_chat_completions);
    svr->Post("/v1/chat/completions", handle_chat_completions);
    svr->Post("/v1/responses",        handle_responses);
    svr->Post("/responses",           handle_responses);
    svr->Post("/v1/messages",         handle_anthropic_messages);
    svr->Post("/v1/messages/count_tokens", handle_anthropic_count_tokens);
    svr->Post("/infill",              handle_infill);
    svr->Post("/embedding",           handle_embeddings); // legacy
    svr->Post("/embeddings",          handle_embeddings);
    svr->Post("/v1/embeddings",       handle_embeddings_oai);
    svr->Post("/tokenize",            handle_tokenize);
    svr->Post("/detokenize",          handle_detokenize);
    svr->Post("/apply-template",      handle_apply_template);
    // LoRA adapters hotswap
    svr->Get ("/lora-adapters",       handle_lora_adapters_list);
    svr->Post("/lora-adapters",       handle_lora_adapters_apply);
    // Control vectors
    svr->Get ("/control-vectors",       handle_control_vectors_list);
    svr->Post("/control-vectors/load",   handle_control_vectors_load);
    svr->Post("/control-vectors/unload", handle_control_vectors_unload);
    svr->Post("/control-vectors/apply",  handle_control_vectors_apply);
    // Save & load slots
    svr->Get ("/slots",               handle_slots);
    svr->Get ("/slots/list",          list_slot_prompts);
    if (!params.slot_save_path.empty()) {
        // these endpoints rely on slot_save_path existing
        svr->Post("/slots/:id_slot",  handle_slots_action);
        svr->Get ("/list",            list_saved_prompts);
        svr->Post("/delete_prompt",   delete_saved_prompt);
        svr->Post("/rename_prompt",   rename_saved_prompt);

    }

    svr->Get ("/version", handle_version);
    if (!params.sql_save_file.empty()) {
        // these endpoints rely on sql_save_file existing
        svr->Post("/load", handle_load);
        svr->Post("/save", handle_save);
        svr->Post("/rename", handle_rename);
        svr->Post("/all", handle_all);
        svr->Post("/sessions", handle_sessions);
        svr->Get ("/sessions", handle_sessions);
        svr->Post("/delete", handle_delete);
        //VACUUM is there for the extension but does not require the extension
        svr->Get ("/vacuum", handle_vacuum);
#ifdef SQLITE3_MODERN_CPP_SUPPORT
        if (sqlite_extension_loaded) {
            svr->Get ("/zstd_get_configs", handle_zstd_get_configs);
            svr->Post("/zstd_incremental_maintenance", handle_zstd_maintenance);
            svr->Post("/zstd_enable_transparent", handle_zstd_enable);
            svr->Post("/zstd_update_transparent", handle_zstd_config_update);
	}
#endif
    }

    // CORS proxy (EXPERIMENTAL, only used by the Web UI for MCP)
    if (params.webui_mcp_proxy) {
        SRV_WRN("%s", "-----------------\n");
        SRV_WRN("%s", "CORS proxy is enabled, do not expose server to untrusted environments\n");
        SRV_WRN("%s", "This feature is EXPERIMENTAL and may be removed or changed in future versions\n");
        SRV_WRN("%s", "-----------------\n");
        svr->Get("/cors-proxy", proxy_handler_get);
        svr->Post("/cors-proxy", proxy_handler_post);
    }
    //
    // Start the server
    //
    if (params.n_threads_http < 1) {
        // +2 threads for monitoring endpoints
        params.n_threads_http = std::max(params.n_parallel + 2, (int32_t) std::thread::hardware_concurrency() - 1);
    }
    log_data["n_threads_http"] =  std::to_string(params.n_threads_http);
    svr->new_task_queue = [&params] { return new httplib::ThreadPool(params.n_threads_http); };

    LOG_INFO("HTTP server listening", log_data);

    // run the HTTP server in a thread - see comment below
    std::thread t([&]() {
        if (!svr->listen_after_bind()) {
            state.store(SERVER_STATE_ERROR);
            return 1;
        }

        return 0;
    });

    ctx_server.queue_tasks.on_new_task([&ctx_server](server_task && task) {
        ctx_server.process_single_task(std::move(task));
        });
    ctx_server.queue_tasks.on_finish_multitask(std::bind(
        &server_context::on_finish_multitask, &ctx_server, std::placeholders::_1));
    ctx_server.queue_tasks.on_update_slots(std::bind(
        &server_context::update_slots, &ctx_server));
    ctx_server.queue_results.on_multitask_update(std::bind(
        &server_queue::update_multitask,
        &ctx_server.queue_tasks,
        std::placeholders::_1,
        std::placeholders::_2,
        std::placeholders::_3
    ));

    shutdown_handler = [&](int) {
        ctx_server.queue_tasks.terminate();
    };

#if defined (__unix__) || (defined (__APPLE__) && defined (__MACH__))
    struct sigaction sigint_action;
    sigint_action.sa_handler = signal_handler;
    sigemptyset (&sigint_action.sa_mask);
    sigint_action.sa_flags = 0;
    sigaction(SIGINT, &sigint_action, NULL);
    sigaction(SIGTERM, &sigint_action, NULL);
#elif defined (_WIN32)
    auto console_ctrl_handler = +[](DWORD ctrl_type) -> BOOL {
        return (ctrl_type == CTRL_C_EVENT) ? (signal_handler(SIGINT), true) : false;
    };
    SetConsoleCtrlHandler(reinterpret_cast<PHANDLER_ROUTINE>(console_ctrl_handler), true);
#endif

    ctx_server.queue_tasks.start_loop();

    svr->stop();
    t.join();

    llama_backend_free();

    return 0;
}
