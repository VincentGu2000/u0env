#!/usr/bin/env bash
###
# @Author: vincent_gu
# @Date: 2025-08-24
# @Description: Unified batch experiment script, supporting data collection (collect) and evaluation (eval) modes
###

# ==================== Default Parameters ====================
MODE=""
TASK_CODE=""
PARALLEL=1
ROSPORT=11311
VLAPORT=8000
VLA_HOST="0.0.0.0"
CONFIG_FILE="exp_setting.csv"
START_LINE=""
END_LINE=""
SPLIT="train"
DEBUG=false

# ==================== Help Information ====================
show_help() {
    echo "Usage: $0 [OPTIONS]"
    echo ""
    echo "Unified batch experiment script, supporting data collection and evaluation modes"
    echo ""
    echo "Required arguments:"
    echo "  -m, --mode MODE       Run mode: collect (data collection) or eval (evaluation)"
    echo ""
    echo "Optional arguments:"
    echo "  -t, --task TASK       Specify task code; if not specified, run all tasks"
    echo "  -p, --parallel N      Number of concurrent episodes per task (default: 1)"
    echo "  --rosport PORT        Starting ROS port (default: 11311)"
    echo "  --vlaport PORT        VLA model bridge port (default: 8000)"
    echo "  --vlahost HOST        VLA inference server host (default: 0.0.0.0 = local;
                          remote GPU eval: pass the GPU machine's IP)"
    echo "  -c, --config FILE     CSV configuration file path (default: exp_setting.csv)"
    echo "  --start N             Start line number (CSV data row, excluding header, starting from 1)"
    echo "  --end N               End line number (inclusive)"
    echo "  --split SPLIT         Specify collection type in collect mode: train (training set) or test (test set)"
    echo "                        train: collect TRAIN_NUM episodes"
    echo "                        test:  collect TEST_NUM episodes"
    echo "  --debug               Debug mode, set Train/Test/Eval count to 1"
    echo "  -h, --help            Show this help message"
    echo ""
    echo "Examples:"
    echo "  $0 --mode collect --split train                    # Collect training set data for all tasks"
    echo "  $0 --mode collect --split test                     # Collect test set data for all tasks"
    echo "  $0 --mode eval                                     # Evaluate all tasks"
    echo "  $0 --mode collect --split train --task pick_pipe0  # Collect training set for a single task"
    echo "  $0 --mode eval --parallel 4                        # Evaluate with 4 concurrent episodes per task"
    echo "  $0 --mode collect --split train --start 2 --end 10 # Collect training set for tasks on rows 2-10"
    echo "  $0 --mode eval --config my_test.csv                # Use custom configuration file"
    exit 0
}

# ==================== Argument Parsing ====================
parse_arguments() {
    while [[ $# -gt 0 ]]; do
        case $1 in
            -m|--mode)
                MODE="$2"
                shift 2
                ;;
            -t|--task)
                TASK_CODE="$2"
                shift 2
                ;;
            -p|--parallel)
                PARALLEL="$2"
                shift 2
                ;;
            --rosport)
                ROSPORT="$2"
                shift 2
                ;;
            --vlaport)
                VLAPORT="$2"
                shift 2
                ;;
            --vlahost)
                VLA_HOST="$2"
                shift 2
                ;;
            -c|--config)
                CONFIG_FILE="$2"
                shift 2
                ;;
            --start)
                START_LINE="$2"
                shift 2
                ;;
            --end)
                END_LINE="$2"
                shift 2
                ;;
            --split)
                SPLIT="$2"
                shift 2
                ;;
            --debug)
                DEBUG=true
                shift
                ;;
            -h|--help)
                show_help
                ;;
            *)
                echo "[ERROR] Unknown argument: $1"
                show_help
                ;;
        esac
    done

    # Check required arguments
    if [ -z "$MODE" ]; then
        echo "[ERROR] Must specify run mode (--mode collect or --mode eval)"
        exit 1
    fi

    if [ "$MODE" != "collect" ] && [ "$MODE" != "eval" ]; then
        echo "[ERROR] Invalid mode: $MODE, must be collect or eval"
        exit 1
    fi

    # Check if configuration file exists
    if [ ! -f "$CONFIG_FILE" ]; then
        echo "[ERROR] Configuration file not found: $CONFIG_FILE"
        exit 1
    fi
}

# ==================== CSV Parsing Function ====================
# Extract fields from a CSV line
parse_csv_line() {
    local line="$1"
    line="${line%$'\r'}"  # Remove trailing \r
    local IFS=','
    read -ra FIELDS <<< "$line"
    
    TASK_CODE_CSV="${FIELDS[0]}"
    INSTRUCTION="${FIELDS[1]}"
    SCENARIO="${FIELDS[2]}"
    TARGET_NAME="${FIELDS[3]}"
    SCN_TYPE="${FIELDS[4]}"
    ROBOT_TYPE="${FIELDS[5]}"
    PLANNER_TYPE="${FIELDS[6]}"
    EVAL_TYPE="${FIELDS[7]}"
    COLLECT_TIMEOUT="${FIELDS[8]}"
    TRAIN_NUM="${FIELDS[9]}"
    TEST_NUM="${FIELDS[10]}"
    EVAL_TIMEOUT="${FIELDS[11]}"
    EVAL_NUM="${FIELDS[12]}"
}

# ========== Data Collection Task (with Concurrency Control) ==========
run_collect_task() {
    local episode_num=$1
    
    # Catch interrupt signal, safely exit current simulation
    CHILD_PIDS=()
    cleanup() {
        echo "[CMD] Interrupt signal caught, terminating all simulations..."
        for pid in "${CHILD_PIDS[@]}"; do
            if kill -0 $pid 2>/dev/null; then
                echo "[CMD] Terminating PID=$pid"
                kill -INT $pid
                wait $pid
            else
                echo "[CMD] PID=$pid does not exist"
            fi
        done
        echo "[CMD] All sub-shells have exited, parent process ending"
        exit 1
    }
    trap cleanup INT TERM

    for ((i=0; i<episode_num; i++)); do
        PORT=$((ROSPORT + i))
        (
            # Define interrupt handler for sub-shell
            cleanup() {
                echo "[CMD] Interrupt signal caught, terminating current simulation..."
                if [ -n "$LAUNCH_PID" ]; then
                    kill -SIGINT $LAUNCH_PID 2>/dev/null || true
                    wait $LAUNCH_PID 2>/dev/null || true
                fi
                exit 1
            }
            trap cleanup INT TERM

            export ROS_MASTER_URI=http://localhost:$PORT
            while true; do
                rosrun bluerov2_control mapper_setup.py "$SCN_TYPE" --target_name "$TARGET_NAME" --task_code "$TASK_CODE_CSV" --episode_num "episode$i" --mode "collect"
                roslaunch ros_ws/src/stonefish_bluerov2/launch/bluerov2_sim.launch \
                    data_path:=$TASK_CODE_CSV/episode$i \
                    robot_type:=$ROBOT_TYPE \
                    scn_type:=$SCN_TYPE \
                    ctl_type:=$PLANNER_TYPE &
                LAUNCH_PID=$!
                echo "[CMD] Launch file started, PID=$LAUNCH_PID"
                sleep 15

                # Publish collection instruction in background
                rostopic pub -1 /collect_instruction std_msgs/String "$INSTRUCTION"
                # Wait for /collect_instruction to return success or exit
                echo "[CMD] Waiting for task result..."
                RESULT=$(timeout $COLLECT_TIMEOUT rostopic echo -n 1 /collect_instruction 2>/dev/null | grep "data:" | awk '{print $2}' | tr -d '"')
                if [ -z "$RESULT" ]; then
                    RESULT=timeout
                fi
                echo "[CMD] Received task result: $RESULT"
                sleep 5  # Wait for data to be fully saved

                # Stop launch and its child processes
                echo "[CMD] Terminating current simulation..."
                kill -SIGINT $LAUNCH_PID 2>/dev/null || true
                wait $LAUNCH_PID 2>/dev/null || true

                # Decide whether to re-collect based on result
                if [ "$RESULT" == "success" ]; then
                    echo "[CMD] Episode $i collection succeeded"
                    break   # Break out of while, proceed to next iteration
                else
                    echo "[CMD] Episode $i collection failed, re-collecting..."
                fi
            done
        ) >"$LOG_DIR/episode_${i}.log" 2>&1 &
        CHILD_PIDS+=($!)

        # Control concurrency: only start NUM_PARALLEL at first, then start one more for each completed one
        if (( (i+1) >= PARALLEL )); then
            wait -n
        fi
        sleep 10
    done

    wait
    echo "[CMD] Task $TASK_CODE_CSV collection completed"
}

# =========== Evaluation Task (with Concurrency Control) ============
run_eval_task() {
    local episode_num=$1
    
    # Catch interrupt signal, safely exit current simulation
    CHILD_PIDS=()
    cleanup() {
        echo "[CMD] Interrupt signal caught, terminating all simulations..."
        for pid in "${CHILD_PIDS[@]}"; do
            if kill -0 $pid 2>/dev/null; then
                echo "[CMD] Terminating PID=$pid"
                kill -INT $pid
                wait $pid
            else
                echo "[CMD] PID=$pid does not exist"
            fi
        done
        echo "[CMD] All sub-shells have exited, parent process ending"
        exit 1
    }
    trap cleanup INT TERM

    # Initialize VLA port pool
    AVAILABLE_VLA_PORTS=()
    for ((j=0; j<PARALLEL; j++)); do
        AVAILABLE_VLA_PORTS+=($((VLAPORT + j)))
    done

    # PID to VLA port mapping
    declare -A PID_TO_VLA_PORT=()

    next_episode=0
    while (( next_episode < episode_num || ${#CHILD_PIDS[@]} > 0 )); do
        # Check completed child processes and release their VLA ports
        NEW_CHILD_PIDS=()
        for pid in "${CHILD_PIDS[@]}"; do
            if ! kill -0 $pid 2>/dev/null; then
                # Process completed, release port
                if [[ -n "${PID_TO_VLA_PORT[$pid]:-}" ]]; then
                    AVAILABLE_VLA_PORTS+=("${PID_TO_VLA_PORT[$pid]}")
                    echo "[CMD] PID=$pid completed, released VLA port ${PID_TO_VLA_PORT[$pid]}"
                    unset PID_TO_VLA_PORT[$pid]
                fi
                wait $pid 2>/dev/null || true
            else
                NEW_CHILD_PIDS+=($pid)
            fi
        done
        CHILD_PIDS=("${NEW_CHILD_PIDS[@]}")

        # If there are available ports and unstarted episodes, start new processes
        while (( ${#AVAILABLE_VLA_PORTS[@]} > 0 && next_episode < episode_num )); do
            # Take a port from the port pool
            VLA_PORT=${AVAILABLE_VLA_PORTS[0]}
            AVAILABLE_VLA_PORTS=("${AVAILABLE_VLA_PORTS[@]:1}")

            i=$next_episode
            ((next_episode++))
            PORT=$((ROSPORT + i))

            echo "[CMD] Starting episode $i, using ROS port $PORT, VLA port $VLA_PORT"

            (
                cleanup() {
                    echo "[CMD] Interrupt signal caught, terminating current simulation..."
                    if [ -n "$LAUNCH_PID" ]; then
                        kill -SIGINT $LAUNCH_PID 2>/dev/null || true
                        wait $LAUNCH_PID 2>/dev/null || true
                    fi
                    exit 1
                }
                trap cleanup INT TERM

                export ROS_MASTER_URI=http://localhost:$PORT
            
                rosrun bluerov2_control mapper_setup.py "$SCN_TYPE" --target_name "$TARGET_NAME" --task_code "$TASK_CODE_CSV" --episode_num "episode$i" --mode "eval"
                roslaunch ros_ws/src/stonefish_bluerov2/launch/bluerov2_eval.launch \
                    data_path:=$TASK_CODE_CSV/episode$i \
                    robot_type:=$ROBOT_TYPE \
                    scn_type:=$SCN_TYPE \
                    eval_type:=$EVAL_TYPE \
                    port:=$VLA_PORT \
                    host:=$VLA_HOST &
                LAUNCH_PID=$!
                echo "[CMD] Launch file started, PID=$LAUNCH_PID"
                sleep 15
                
                # Continuously publish instruction in background to ensure Bridge receives it
                # 先等 ROS master 就绪再发布，避免指令发早了丢失
                (
                    until timeout 5 rostopic list >/dev/null 2>&1; do sleep 2; done
                    exec rostopic pub -r 1 /task_description std_msgs/String "$INSTRUCTION"
                ) &
                TOPIC_PID=$!

                # Record start time
                START_TIME=$(date +%s)

                # Wait for task result (loop filtering, stop background publishing when instruction text is received)
                echo "[CMD] Waiting for task result..."
                RESULT=""
                while true; do
                    MSG=$(timeout 5 rostopic echo -n 1 /collect_instruction 2>/dev/null | grep "data:" | awk '{print $2}' | tr -d '"')

                    # When instruction text is received (not success/exit), Bridge has accepted it, stop background publishing
                    if [ -n "$MSG" ] && [ "$MSG" != "success" ] && [ "$MSG" != "exit" ]; then
                        if kill -0 $TOPIC_PID 2>/dev/null; then
                            kill $TOPIC_PID 2>/dev/null
                            echo "[CMD] Bridge has received instruction: $MSG"
                        fi
                    fi

                    # Exit when evaluation result is received
                    if [ "$MSG" == "success" ] || [ "$MSG" == "exit" ]; then
                        RESULT="$MSG"
                        break
                    fi

                    # Timeout check
                    ELAPSED=$(($(date +%s) - START_TIME))
                    if [ $ELAPSED -ge $EVAL_TIMEOUT ]; then
                        RESULT=timeout
                        kill $TOPIC_PID 2>/dev/null
                        break
                    fi
                done
                echo "[CMD] Received task result: $RESULT"

                # Calculate task duration (seconds)
                END_TIME=$(date +%s)
                ELAPSED_TIME=$((END_TIME - START_TIME))

                # Record result to CSV (including duration)
                echo "$i,$RESULT,$ELAPSED_TIME" >> "$RESULT_FILE"

                sleep 5  # Wait for data to be fully saved

                # Stop launch
                echo "[CMD] Terminating current simulation..."
                kill -SIGINT $LAUNCH_PID 2>/dev/null || true
                wait $LAUNCH_PID 2>/dev/null || true
            ) >"$LOG_DIR/episode_${i}.log" 2>&1 &
            CHILD_PIDS+=($!)
            PID_TO_VLA_PORT[$!]=$VLA_PORT

            sleep 10
        done

        # If there are still child processes running, wait for any one to complete
        if (( ${#CHILD_PIDS[@]} > 0 && next_episode < episode_num )); then
            wait -n
        elif (( ${#CHILD_PIDS[@]} > 0 )); then
            # All episodes have been started, wait for remaining child processes to complete
            wait -n
        fi
    done

    echo "[CMD] Task $TASK_CODE_CSV evaluation completed"
    echo "[CMD] Results saved to $RESULT_FILE"
}

# ==================== Main Program ====================
main() {
    parse_arguments "$@"

    echo "=========================================="
    echo "batch_run.sh - Unified Experiment Script"
    echo "=========================================="
    echo "Mode: $MODE"
    echo "Configuration file: $CONFIG_FILE"
    echo "Concurrency: $PARALLEL"
    echo "ROS starting port: $ROSPORT"
    if [ "$MODE" == "collect" ]; then
        echo "Collection type: $SPLIT (training set: train, test set: test)"
    fi
    if [ "$MODE" == "eval" ]; then
        echo "VLA port: $VLAPORT"
        echo "VLA host: $VLA_HOST"
    fi
    if [ -n "$TASK_CODE" ]; then
        echo "Specified task: $TASK_CODE"
    elif [ -n "$START_LINE" ] || [ -n "$END_LINE" ]; then
        echo "Run range: rows ${START_LINE:-1} to ${END_LINE:-end}"
    else
        echo "Run range: all tasks"
    fi
    echo "=========================================="

    # Read CSV and execute tasks
    task_count=0
    skipped_header=false
    current_line=0
    
    while IFS= read -r line || [ -n "$line" ]; do
        # Skip header
        if [ "$skipped_header" = false ]; then
            skipped_header=true
            continue
        fi
        
        # Skip empty lines
        [ -z "$line" ] && continue
        
        ((current_line++))
        
        # Line range filtering
        if [ -n "$START_LINE" ] && (( current_line < START_LINE )); then
            continue
        fi
        if [ -n "$END_LINE" ] && (( current_line > END_LINE )); then
            break
        fi
        
        # Parse CSV line
        parse_csv_line "$line"
        
        # If a task code is specified, only run that task
        if [ -n "$TASK_CODE" ] && [ "$TASK_CODE_CSV" != "$TASK_CODE" ]; then
            continue
        fi
        
        echo "[CMD] Processing task: $TASK_CODE_CSV (line: $current_line)"
        
        # Debug mode: override Train/Test/Eval count to 1
        if [ "$DEBUG" == true ]; then
            TRAIN_NUM=1
            TEST_NUM=1
            EVAL_NUM=1
            echo "[DEBUG] Debug mode: Train/Test/Eval count set to 1"
        fi
        
        # Set log directory and result file
        if [ "$MODE" == "collect" ]; then
            LOG_DIR="dataset/origin/$TASK_CODE_CSV/logs"
            mkdir -p "$LOG_DIR"
            # Select collection count based on --split parameter
            if [ "$SPLIT" == "train" ]; then
                episode_num=$TRAIN_NUM
                echo "[CMD] Collecting training set, count: $episode_num"
            else
                episode_num=$TEST_NUM
                echo "[CMD] Collecting test set, count: $episode_num"
            fi
        else
            LOG_DIR="dataset/eval/$TASK_CODE_CSV/logs"
            RESULT_FILE="dataset/eval/$TASK_CODE_CSV/results.csv"
            mkdir -p "$LOG_DIR"
            mkdir -p "$(dirname $RESULT_FILE)"
            echo "episode,result" > "$RESULT_FILE"
            episode_num=$EVAL_NUM
        fi
        
        # Execute task based on mode
        if [ "$MODE" == "collect" ]; then
            run_collect_task $episode_num
        else
            run_eval_task $episode_num
        fi
        
        ((task_count++))
        echo "[CMD] Continue reading CSV"
    done < "$CONFIG_FILE"

    echo "=========================================="
    if [ "$MODE" == "collect" ]; then
        echo "[CMD] All collections completed! Total tasks processed: $task_count"
    else
        echo "[CMD] All evaluations completed! Total tasks processed: $task_count"
    fi
    echo "=========================================="
}

# Execute main program
main "$@"
