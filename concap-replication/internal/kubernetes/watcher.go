package kubernetes

import (
	"context"
	"errors"
	"fmt"
	"log"
	"strings"
	"sync"
	"time"

	apiv1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/watch"
	v1 "k8s.io/client-go/kubernetes/typed/core/v1"
	"k8s.io/client-go/tools/cache"
	toolsWatch "k8s.io/client-go/tools/watch"
)

// PodReadyTimeout bounds how long WaitForPodReady blocks before giving up. It is
// a backstop for conditions that never resolve on their own but are not caught
// by fatalWaitingReasons (e.g. an unschedulable pod). It is a package var so
// tests can shorten it; the default is generous enough for a first-time registry
// pull of a large image.
var PodReadyTimeout = 5 * time.Minute

// fatalWaitingReasons are container "waiting" reasons that will not clear without
// intervention, so blocking for readiness is pointless -- fail fast instead. The
// most common in concap is ImagePullBackOff for a locally-built image that was
// never loaded into (or was GC'd from) the node's containerd; images/preload.sh
// is what loads them.
var fatalWaitingReasons = map[string]bool{
	"ImagePullBackOff":           true,
	"InvalidImageName":           true,
	"CreateContainerConfigError": true,
	"CrashLoopBackOff":           true,
}

type PodWatcher struct {
	podsClient v1.PodInterface
	waiters    map[string]*podWaiter
	mu         sync.Mutex
}

type podWaiter struct {
	events chan *apiv1.Pod
	done   chan struct{}
}

func NewPodWatcher(podsClient v1.PodInterface) PodWatcher {
	return PodWatcher{
		podsClient: podsClient,
		waiters:    make(map[string]*podWaiter),
	}
}

func (pw *PodWatcher) Start(ctx context.Context) <-chan error {
	errCh := make(chan error, 1)
	go func() {
		defer close(errCh)
		if err := pw.WatchPods(ctx); err != nil {
			errCh <- err
		}
	}()
	return errCh
}

// WaitForPodReady blocks until the pod is in the running phase and all the containers are ready.
//
// First it adds the pod with a corresponding channel to the eventsChans map for PodWatcher.
// Then it waits for updates from the PodWatcher for the desired phase to be reached.
func (pw *PodWatcher) WaitForPodReady(ctx context.Context, podName string) (*apiv1.Pod, error) {
	pw.mu.Lock()
	waiter, exists := pw.waiters[podName]
	if exists {
		pw.mu.Unlock()
		return nil, fmt.Errorf("pod %s is already being watched", podName)
	}
	waiter = &podWaiter{
		events: make(chan *apiv1.Pod, 1),
		done:   make(chan struct{}),
	}
	pw.waiters[podName] = waiter
	pw.mu.Unlock()

	defer func() {
		pw.mu.Lock()
		if current, ok := pw.waiters[podName]; ok && current == waiter {
			delete(pw.waiters, podName)
			close(waiter.done)
		}
		pw.mu.Unlock()
	}()

	ctx, cancel := context.WithTimeout(ctx, PodReadyTimeout)
	defer cancel()

	lastStatus := "no status reported yet"
	for {
		select {
		case pod := <-waiter.events:
			if pod.Status.Phase == apiv1.PodRunning && isPodReady(pod) {
				// Pod has reached desired phase and stop watching the pod
				return pod, nil
			}
			if container, reason, message, fatal := podStartupFailure(pod); fatal {
				return nil, fmt.Errorf(
					"pod %s will not become ready: container %q stuck in %s: %s "+
						"(for a locally-built concap image, load it into the node with images/preload.sh)",
					podName, container, reason, strings.TrimSpace(message))
			}
			lastStatus = podStatusSummary(pod)
		case <-ctx.Done():
			if errors.Is(ctx.Err(), context.DeadlineExceeded) {
				return nil, fmt.Errorf(
					"timed out after %s waiting for pod %s to be ready (last status: %s)",
					PodReadyTimeout, podName, lastStatus)
			}
			return nil, ctx.Err()
		}
	}
}

// containerStatuses returns the pod's init and regular container statuses joined,
// in init-then-regular order (the order they must become ready).
func containerStatuses(pod *apiv1.Pod) []apiv1.ContainerStatus {
	statuses := make([]apiv1.ContainerStatus, 0,
		len(pod.Status.InitContainerStatuses)+len(pod.Status.ContainerStatuses))
	statuses = append(statuses, pod.Status.InitContainerStatuses...)
	statuses = append(statuses, pod.Status.ContainerStatuses...)
	return statuses
}

// podStartupFailure reports the first container (init or regular) stuck in a
// waiting state that will not clear without intervention. fatal is false when no
// such container exists, in which case the pod may still become ready.
func podStartupFailure(pod *apiv1.Pod) (container, reason, message string, fatal bool) {
	for _, cs := range containerStatuses(pod) {
		if w := cs.State.Waiting; w != nil && fatalWaitingReasons[w.Reason] {
			return cs.Name, w.Reason, w.Message, true
		}
	}
	return "", "", "", false
}

// podStatusSummary renders a short human-readable status for timeout diagnostics,
// preferring the first waiting container's reason over the bare pod phase.
func podStatusSummary(pod *apiv1.Pod) string {
	for _, cs := range containerStatuses(pod) {
		if w := cs.State.Waiting; w != nil {
			if msg := strings.TrimSpace(w.Message); msg != "" {
				return fmt.Sprintf("%s (%s: %s)", pod.Status.Phase, w.Reason, msg)
			}
			return fmt.Sprintf("%s (%s)", pod.Status.Phase, w.Reason)
		}
	}
	return string(pod.Status.Phase)
}

// isPodReady checks if all the containers in the pod are ready.
func isPodReady(pod *apiv1.Pod) bool {
	for _, container := range pod.Status.ContainerStatuses {
		if !container.Ready {
			return false
		}
	}
	return true
}

// WatchPods watches all pods in the namespace and sends events to the corresponding channels.
func (pw *PodWatcher) WatchPods(ctx context.Context) error {
	watchFunc := func(options metav1.ListOptions) (watch.Interface, error) {
		timeout := int64(60 * 60 * 2) // 2 hours
		return pw.podsClient.Watch(ctx, metav1.ListOptions{TimeoutSeconds: &timeout})
	}
	watcher, err := toolsWatch.NewRetryWatcher("1", &cache.ListWatch{WatchFunc: watchFunc})
	if err != nil {
		return err
	}
	defer watcher.Stop()

	for {
		select {
		case <-ctx.Done():
			// The context is done, so we stop the watcher and exit
			return nil
		case event, ok := <-watcher.ResultChan():
			if !ok {
				return fmt.Errorf("watch channel is closed")
			}
			pod, ok := event.Object.(*apiv1.Pod)
			if !ok {
				log.Printf("Unexpected event object while watching pods: %T", event.Object)
				continue // should not happen, only listen to pod events
			}
			pw.notify(pod)
		}
	}
}

func (pw *PodWatcher) notify(pod *apiv1.Pod) {
	pw.mu.Lock()
	waiter, exists := pw.waiters[pod.Name]
	pw.mu.Unlock()
	if !exists {
		return
	}

	select {
	case <-waiter.done:
		return
	default:
	}

	select {
	case waiter.events <- pod:
		return
	default:
	}

	select {
	case <-waiter.events:
	default:
	}

	select {
	case waiter.events <- pod:
	case <-waiter.done:
	}
}
